"""Ode to Joy v2: the Europe map at 18 x 12 cells (1.5 x D-Day each way), dressed exactly as D-Day is: D-Day's own
hex tiles (towns, farms, woods, roads) placed by reference on its own lattice, their own ground pictures stamped
under them, the big rivers real water crossed only by bridges, 59 towns, depots beside the roads (design
decisions of 2026-11-07; docs/v2-design.md).

    python fetch_data.py                   # once: the open data into data/raw (docs/BUILDING.md)
    python build_v2.py                     # writes mod/OdeToJoy
    python build_v2.py --check             # ... and runs the R.U.S.E. 2.0 build on it, writing nothing
    python build_v2.py --instance D:\\Games\\RUSE-OdeToJoy   # ... and builds a playable modded copy there
    python build_v2.py --fresh             # the relief, land cover, towns and hex plan made again (build/v2_*)
    python build_v2.py --movement-check    # ... and the movement worked out offline (europa/collision.check;
                                           # exit 3 when something is off the main piece or a road by a town cut)
    python build_v2.py --game E:\\SteamLibrary\\steamapps\\common\\R.U.S.E   # the game folder, when Steam can't
                                           # tell (or $RUSE_GAME_DIR); it is only read

Run with the project's .venv (tools/setup.ps1). Every step is the same on every run (fixed seeds). The first run
makes the groundwork and the caches read from D-Day in build/ (ODE_BUILD_DIR moves them; ODE_MOD_DIR the mod).
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import build_map as BM
from europa import collision as CO, config as C, dday, emit, geo, placement, relief, seablocks, sectors as SEC
from europa import ddaytiles as T, hexdress as HD, hexplan as HP, rivers as RV, v2prep
from europa import project as P
from europa.sectors_plan import SECTORS

T0 = time.time()
COAT_COLOUR = "#5a5644"          # under everything: the sea bed and the lakes' floors
RIVER_BED = "#3b3a2c"            # a river's floor, under its water
BED_STROKE_M = 50.0              # the bed painted in `line` strokes at most this long along each river,
BED_BEND_M = 2.0                 # ... shorter where its centre line bends more than this off the stroke's line (50 m
                                 # chords alone left 290 of 1,606 strokes 8 to 21 m off the water)
BED_PAST_M = 2.0                 # ... reaching this far past the water's edge
RELIEF_PAST = 64.0               # map units the relief stroke reaches past the map's edge (see its stroke)
RELIEF_GROW = 1.0 + RELIEF_PAST / (C.MAP_H / 2)   # ... as one factor on both its sides
ROAD_JOIN = 6000.0               # map units: the tiles' roads meet at their edges' middles exactly
ROAD_MEET = 1.0                  # map units: two tile roads' ends this near are one joint (they meet within 0.05)
EDGE_MID_M = 0.5                 # ... a joint this near a hex edge's middle (game metres) is where two tiles meet
TOWN_RIM_M = T.HEX_A / C.M       # game metres round a flattened town (and HQ) the ground eases back to its own: a hex
FLAT_SHORE_M = 30.0              # ... the flattening fading out this near the water (sea, lakes, rivers): shores and
                                 # river banks keep the heights the rivers' beds and water levels were cut to (v2prep)
SHORE_RISE_DEG = 30.0            # ... and the ground moving at most this rise a metre from the water (a coast town
                                 # 40 m over its shore: no cliff above the beach, the flat begins ~70 m inland)


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


BM.log = log


ROAD_TOUCH = 5400.0              # map units: a road's end this near another road's line meets it (the engine joins within ROAD_JOIN)


def split_at_ends(lines: list, tol: float = ROAD_MEET) -> list:
    """Each road cut where another road's end lies on it (not at its own ends): a junction tile's branch ends on its
    through road (ddaytiles._road_paths), and the engine links only a road's ends (RoadNet.add_road), so once roads
    are joined into long ones two of them can each end on the other's middle and no order joins both. Cut there,
    every junction is ends meeting ends, which join in any order."""
    from scipy.spatial import cKDTree
    arrs = [np.asarray(ln, float) for ln in lines]
    ends = np.array([a[i] for a in arrs for i in (0, -1)])
    tree = cKDTree(ends)
    out = []
    for a in arrs:
        cuts = []   # (segment index, point)
        lo = a.min(axis=0) - tol
        hi = a.max(axis=0) + tol
        for k in tree.query_ball_point((lo + hi) / 2, float(np.hypot(*(hi - lo))) / 2 + tol):
            e = ends[k]
            if min(np.hypot(*(e - a[0])), np.hypot(*(e - a[-1]))) <= tol:
                continue
            ab = a[1:] - a[:-1]
            t = np.clip(((e - a[:-1]) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
            d = np.hypot(*(a[:-1] + t[:, None] * ab - e).T)
            i = int(np.argmin(d))
            if d[i] <= tol:
                cuts.append((i + float(t[i]), e))
        if not cuts:
            out.append(a)
            continue
        cuts.sort(key=lambda c: c[0])
        piece, last = [a[0]], 0
        for pos, e in cuts:
            i = int(pos)
            piece += [a[j] for j in range(last + 1, i + 1)] + [e]
            if len(piece) >= 2 and np.hypot(*(piece[-1] - piece[0])) > 0:
                out.append(np.asarray(piece))
            piece, last = [e], i
        piece += [a[j] for j in range(last + 1, len(a))]
        if len(piece) >= 2 and np.hypot(*(piece[-1] - piece[0])) > 0:
            out.append(np.asarray(piece))
    return out


def order_roads(lines: list) -> list:
    """The roads in an order the engine's network joins them all in: RoadNet.add_road links each new road's ENDS to
    the nearest point of the roads already there, so a road whose end meets another road's middle (a junction tile's
    branch on its through road) must come after that road; ends meeting ends join in any order. A topological sort
    over those contacts (a cycle, two roads each ending on the other's middle, is broken at its first road)."""
    from scipy.spatial import cKDTree
    import heapq as _hq
    n = len(lines)
    pts = np.concatenate([np.asarray(ln, float) for ln in lines])
    owner = np.concatenate([np.full(len(ln), i) for i, ln in enumerate(lines)])
    tree = cKDTree(pts)
    after: dict = {i: set() for i in range(n)}   # i -> roads that must come after i
    need = [0] * n
    for j, ln in enumerate(lines):
        ln = np.asarray(ln, float)
        for end in (ln[0], ln[-1]):
            for k in tree.query_ball_point(end, ROAD_TOUCH * 3):
                i = int(owner[k])
                if i == j:
                    continue
                other = np.asarray(lines[i], float)
                if min(np.hypot(*(end - other[0])), np.hypot(*(end - other[-1]))) <= ROAD_TOUCH:
                    continue                          # end on end: joins in either order
                seg_a, seg_b = other[:-1], other[1:]
                ab = seg_b - seg_a
                t = np.clip(((end - seg_a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
                if np.min(np.hypot(*(seg_a + t[:, None] * ab - end).T)) <= ROAD_TOUCH and j not in after[i]:
                    after[i].add(j)
                    need[j] += 1
    order, done = [], [False] * n
    ready = [(-len(lines[i]), i) for i in range(n) if need[i] == 0]
    _hq.heapify(ready)
    while len(order) < n:
        if not ready:                                 # a cycle: take the first road left
            i = next(k for k in range(n) if not done[k])
            need[i] = 0
            _hq.heappush(ready, (-len(lines[i]), i))
        _l, i = _hq.heappop(ready)
        if done[i]:
            continue
        done[i] = True
        order.append(i)
        for j in after[i]:
            need[j] -= 1
            if need[j] == 0 and not done[j]:
                _hq.heappush(ready, (-len(lines[j]), j))
    return [lines[i] for i in order]


def join_roads(lines: list, tol: float = ROAD_MEET) -> list:
    """The tile roads joined end to end into longer polylines wherever exactly two of their ends meet at a hex edge's
    middle (where two tiles' roads always meet, one from each side), so no river crossing is split between two roads
    at a hex edge: a split crossing got two half bridges, or one ending in the water (the Danube's at (3350405,
    2062320): review 2026-11-07). Ends where three or more meet (a tile's hub) and dead ends stay ends; a ring made
    of joints alone is cut at one of them. Each piece keeps its points, turned where the road runs the other way."""
    from scipy.spatial import cKDTree
    n = len(lines)
    if not n:
        return []
    lines = [np.asarray(ln, float) for ln in lines]
    ends = np.array([ln[0] for ln in lines] + [ln[-1] for ln in lines])   # end e < n: line e's first; e >= n: its last
    up = list(range(2 * n))

    def root(a):
        while up[a] != a:
            up[a] = up[up[a]]
            a = up[a]
        return a
    for a, b in cKDTree(ends).query_pairs(tol):
        up[root(a)] = root(b)
    node = [root(e) for e in range(2 * n)]
    members: dict = {}
    for e in range(2 * n):
        members.setdefault(node[e], []).append(e)

    def at_edge_middle(p) -> bool:
        cx, cy = T.site(*T.site_of(float(p[0]), float(p[1])))
        return any(math.dist(T.edge_mid(cx, cy, k), p) <= EDGE_MID_M * C.M for k in range(6))
    joints = {nd for nd, es in members.items()
              if len(es) == 2 and es[0] % n != es[1] % n and at_edge_middle(ends[es[0]])}
    used = [False] * n

    def chain(e: int) -> np.ndarray:
        """The road from end `e` on through every joint (each piece turned to run on from the last)."""
        pieces = []
        while True:
            used[e % n] = True
            pieces.append(lines[e % n] if e < n else lines[e % n][::-1])
            far = (e + n) % (2 * n)
            if node[far] not in joints:
                break
            a, b = members[node[far]]
            nxt = b if a == far else a
            if used[nxt % n]:
                break
            e = nxt
        return np.vstack([pieces[0]] + [p[1:] for p in pieces[1:]])
    out = []
    for e in range(2 * n):                     # from every end that isn't a joint: dead ends, hubs
        if not used[e % n] and node[e] not in joints:
            out.append(chain(e))
    for e in range(n):                         # what is left are rings of joints alone: each cut at one of them
        if not used[e]:
            out.append(chain(e))
    return out


def bed_strokes(rivers: list) -> list:
    """A river's floor, darker than the coat, under its water: `paint` lines along each river (BED_STROKE_M at most,
    shorter in its bends: BED_BEND_M), half its width + BED_PAST_M to each side, the brush's own soft fall-off
    (darkest along the middle). One stroke over the whole map clipped to the rivers (the relief's area 2) was taken
    for solid by the paint's shortcuts and painted the whole ground that colour, every stamp gone (review
    2026-11-07); short lines keep each stroke's box small."""
    from rusemod.brush import Stroke

    def off(q) -> float:          # the farthest of the points q from the line between its ends (map units)
        a, ab = q[0], q[-1] - q[0]
        t = np.clip(((q - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        return float(np.max(np.hypot(*(q - (a + t[:, None] * ab)).T)))
    out = []
    per = max(1, int(round(BED_STROKE_M / RV.STEP_M)))
    for rv in rivers:
        p = rv.pts
        k = 0
        while k < len(p) - 1:
            e = min(len(p) - 1, k + per)
            while e > k + 1 and off(p[k:e + 1]) > BED_BEND_M * C.M:
                e -= 1
            if np.hypot(*(p[e] - p[k])) > 0:
                out.append(Stroke("paint", float(p[k, 0]), float(p[k, 1]), (rv.width_m / 2 + BED_PAST_M) * C.M,
                                  shape="line", x2=float(p[e, 0]), y2=float(p[e, 1]), colour=RIVER_BED, clear=False,
                                  edge="hard"))   # (full colour to the water's edge: a soft one left 4% there)
            k = e
    return out


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def town_groups(plan) -> list:
    """The town and HQ hexes in groups flattened as one: each town's hexes (a D-Day cluster's tiles need not touch:
    (2, 27, 11, 3) leaves a hex between), with every HQ hex and other town touching them: [[(i, j), ...], ...]."""
    up: dict = {}

    def root(a):
        while up[a] != a:
            up[a] = up[up[a]]
            a = up[a]
        return a
    for ks in plan.towns.values():
        for k in ks:
            up.setdefault(k, k)
            up[root(k)] = root(ks[0])
    for k in plan.hq_hexes.values():
        up.setdefault(k, k)
    for k in list(up):
        for di, dj in T.NEIGHBOUR.values():
            v = (k[0] + di, k[1] + dj)
            if v in up:
                up[root(v)] = root(k)
    out: dict = {}
    for k in up:
        out.setdefault(root(k), []).append(k)
    return [sorted(g) for _r, g in sorted(out.items())]


def flatten_towns(h: np.ndarray, land: np.ndarray, to_water: np.ndarray, plan, px_m: float) -> np.ndarray:
    """The relief made flat under every town and HQ hex, as D-Day's town tiles stand on flat ground (0.1-1.4 deg;
    ours stood on 8-23 deg in the mountains: mountain-look report 2026-11-07): each group of them (town_groups) at
    the mean height of its land, the ground round it eased back to its own over one hex (TOWN_RIM_M, smoothstep;
    where two rims meet, the nearer group's), fading out within FLAT_SHORE_M of the water (`to_water`: game metres
    from the nearest) and moving no sample more than SHORE_RISE_DEG's rise over its way from there. A new array; `h`
    as v2prep's (game metres, north row first)."""
    rows, cols = h.shape
    out = h.astype(np.float64)
    pull = np.zeros(h.shape, np.float32)           # how far toward its group's height each sample goes (0..1)
    goal = np.zeros(h.shape, np.float32)
    rim = TOWN_RIM_M / px_m                        # samples
    pad = int(math.ceil(rim)) + 2
    dry = land & (to_water > 0)
    for keys in town_groups(plan):
        core = np.zeros(h.shape, bool)
        for k in keys:
            rs, cs, inside = HP._inside(plan.hexes[k], h.shape)
            core[rs, cs] |= inside
        rr, cc = np.nonzero(core)
        if not len(rr):
            continue
        r0, r1 = max(0, rr.min() - pad), min(rows, rr.max() + pad + 1)
        c0, c1 = max(0, cc.min() - pad), min(cols, cc.max() + pad + 1)
        win = core[r0:r1, c0:c1]
        own = win & dry[r0:r1, c0:c1]
        level = float(out[r0:r1, c0:c1][own].mean()) if own.any() else float(out[r0:r1, c0:c1][win].mean())
        w = _smoothstep(1.0 - ndimage.distance_transform_edt(~win) / rim).astype(np.float32)
        p, g = pull[r0:r1, c0:c1], goal[r0:r1, c0:c1]   # (views: written through)
        nearer = w > p
        p[nearer], g[nearer] = w[nearer], level
    pull *= _smoothstep(to_water / FLAT_SHORE_M).astype(np.float32)
    pull[~land] = 0.0
    lim = to_water * math.tan(math.radians(SHORE_RISE_DEG))
    out += np.clip(pull * (goal - out), -lim, lim)
    return out.astype(h.dtype)


def real_elevation(prep, shape: tuple) -> np.ndarray:
    """The real elevation (metres) on the relief's grid, north row first: v2prep's (Prep.elev) where it has it, else
    build/elev_1km.npy (the same frame) resized onto the grid."""
    e = getattr(prep, "elev", None)
    if e is not None and tuple(e.shape) == tuple(shape):
        return np.asarray(e, np.float32)
    return BM.resize(np.load(C.BUILD / "elev_1km.npy"), shape[0], shape[1])


def _log_objects(plan, clumps: list, sections: list) -> None:
    """The objects the scenery's places put on the map (HD.block_shapes' counts): all, the small blocks', and the
    mountains' (their small blocks, and the road and town tiles kept on them)."""
    try:
        shapes = HD.block_shapes({int(s.block) for s in sections if s.block is not None})
    except Exception as exc:     # (the counts need D-Day's scenery read once; never worth failing the build for)
        log(f"objects: not counted ({exc})")
        return
    total = sum(n for n in HD.objects_placed(sections).values())
    small = sum(shapes[b][3] for b, _x, _y, _t in clumps)
    on_mtn = sum(shapes[b][3] for b, x, y, _t in clumps
                 if (hx := plan.hexes.get(T.site_of(x, y))) is not None and hx.cls in HD.MOUNTAIN)
    kept = sum(shapes[hx.tile][3] for hx in plan.hexes.values() if hx.cls in HD.MOUNTAIN and hx.tile is not None)
    log(f"objects: {total:,} placed in all, {small:,} of them small blocks; on the mountains {on_mtn:,} of small "
        f"blocks (by the hex of each place) and {kept:,} of the road and town tiles kept there")


def erase_types(facts) -> tuple:
    """Every scenery type D-Day's own scenery uses that an erase may take (all but its bridges, which take_out
    takes, its road pieces and level-design markers, which always stay), named one by one: an erase naming groups
    in `what` would open its whole ground to every unit after the mod's own sea and river blocks
    (build.cleared_woods), and a grown map's movement starts open anyway (bigmap.lattice)."""
    from rusemod.scenery import ERASE_GROUPS
    sc, descs = dday._read_game()
    out = set(facts.untyped)
    for n in sc.names:
        d = descs.get(n)
        if d is not None and d.group in ERASE_GROUPS and not d.bridge:
            out.add(n)
    return tuple(sorted(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run the R.U.S.E. 2.0 build, writing nothing")
    ap.add_argument("--instance", help="build a playable modded copy of the game in this folder")
    ap.add_argument("--fresh", action="store_true", help="make the relief, land cover, towns and hex plan again")
    ap.add_argument("--no-scenery", action="store_true",
                    help="a diagnosis build: no tiles placed, no cover, no woods or towns in the movement")
    ap.add_argument("--no-stamps", action="store_true", help="a diagnosis build: the ground picture not stamped")
    ap.add_argument("--movement-check", action="store_true",
                    help="work the mod's movement out offline on the engine's own code (a few minutes; no game build); "
                         "exit 3 when it isn't well")
    ap.add_argument("--game", help="the R.U.S.E. folder (default: $RUSE_GAME_DIR, else found through Steam); "
                                   "only read, never written")
    args = ap.parse_args()
    if not (C.RUSE20 / "src" / "rusemod").is_dir():
        raise SystemExit("The R.U.S.E. 2.0 engine (RUSE-2.0-Project) is not checked out: run tools\\setup.ps1")
    if not (C.RUSE20 / "src" / "rusemod" / "scenery_counts.py").is_file():   # (a file the patch adds)
        raise SystemExit("The engine patch (patches/ruse20-engine-all.patch) is not applied to RUSE-2.0-Project: run "
                         "tools\\setup.ps1. The stock engine can't build this map.")
    if args.game:
        if not C.is_game(args.game):
            raise SystemExit(f"--game {args.game!r} is not an R.U.S.E. folder (no RUSE.exe and Data\\PC in it)")
        C.GAME = Path(args.game)
    log(f"game: {C.GAME} (read only)")
    from rusemod import bigmap, newmap, presets
    from rusemod.brush import Stroke, strokes_toml
    from rusemod.nav import blocks_toml
    from rusemod.roadnet import Road, RoadNet, TakeOut, roads_toml
    from rusemod.scenario import Move, Place, Remove, Spawn, Start, places_toml, scenario_toml
    from rusemod.scenery import ERASE_MAX, EraseArea, objects_toml, sections_toml
    from rusemod.sectors import Sectors

    mod = C.MOD
    folder = mod / "maps" / C.PACK
    if mod.exists():
        shutil.rmtree(mod)
    folder.mkdir(parents=True)
    W, H = C.MAP_W, C.MAP_H

    # --- the copied map's facts (D-Day, read-only) ---
    scen = presets.copy_scenario(C.GAME, dday.PACK, None)
    facts = presets.read_facts(C.GAME, dday.PACK, scen)
    sea_z = facts.sea
    log(f"built on {dday.PACK}: scenario {scen}, sea at z {sea_z:.0f}")

    # --- the groundwork: relief with the rivers cut in, land cover, towns, the hex plan ---
    prep = v2prep.prepare(log, fresh=args.fresh)
    h, land, plan, rivers = prep.height, prep.land, prep.plan, prep.rivers
    tiles = T.load(log)
    rows_r, cols_r = h.shape
    px_m = (W / C.M) / cols_r
    river_water = RV.near_mask(rivers, rows_r, cols_r)
    wet_r = ~(land & ~river_water)
    to_water = ndimage.distance_transform_edt(~wet_r) * px_m    # game metres from the nearest water
    del wet_r
    # the towns and HQs on flat ground (before the heightmap is written and the depots' slopes are read)
    h0 = h
    h = flatten_towns(h, land, to_water, plan, px_m)
    prep.height = h
    moved = np.abs(h.astype(np.float64) - h0) > 0.05
    log(f"relief: {len(town_groups(plan))} town and HQ groups flattened, {moved.sum() * px_m * px_m / 1e4:,.0f} ha "
        f"moved (by {np.abs(h - h0)[moved].mean() if moved.any() else 0.0:.1f} m on average, "
        f"{np.abs(h - h0).max():.1f} at most)")
    del h0, moved
    relief_dir = mod / "files" / "terrain"
    lo, hi = relief.heightmap_png(h, relief_dir / "europa.png")
    gy, gx = np.gradient(h.astype(np.float64), px_m)
    slope_r = np.degrees(np.arctan(np.hypot(gx, gy)))
    elev_r = real_elevation(prep, h.shape)
    areas = HD.area_picture(land, river_water, plan, slope_r, elev_r)
    emit.write(relief_dir / "europa-areas.png", relief.png16(areas[::-1]))
    emit.write(relief_dir / "europa-credit.toml", emit.CREDITS)
    log(f"areas: rock on {(areas == HD.ROCK_AREA).sum() * px_m * px_m / 1e4:,.0f} ha, snow on "
        f"{(areas == HD.SNOW_AREA).sum() * px_m * px_m / 1e4:,.0f} ha of the free mountain hexes "
        f"({sum(1 for hx in plan.hexes.values() if HD._mountain_free(hx)):,}: "
        + ", ".join(f"{c} {sum(1 for hx in plan.hexes.values() if hx.cls == c and hx.kind != HP.WATER):,}"
                    for c in HD.MOUNTAIN) + " hexes in all)")
    lab, n = ndimage.label(land, np.ones((3, 3), bool))
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    reach_r = lab == (1 + int(np.argmax(sizes)))
    log(f"land: {n} pieces; the mainland (with the causeways) holds {reach_r.sum() / land.sum():.1%} of it")
    wet_near = RV.near_mask(rivers, rows_r, cols_r, extra_m=10.0)

    def at_r(a, x, y):
        return a[min(rows_r - 1, max(0, int(y / H * rows_r))), min(cols_r - 1, max(0, int(x / W * cols_r)))]

    # --- roads: the tiles' own asphalt, the biggest piece of it (one network) ---
    main = HP.road_component(plan, tiles)
    # every junction a meeting of ends (a junction tile's branch ends on its through road: split there), then simpler
    tile_lines = [geo.simplify(ln, 0.8 * C.M) for ln in split_at_ends(HP.road_lines(plan, tiles))]
    # one road through every hex edge two tiles' roads meet at, so the build never splits a crossing between two
    road_lines = join_roads(tile_lines)
    road_lines = order_roads(road_lines)
    rn = RoadNet()
    for ln in road_lines:
        rn.add_road([tuple(map(float, p)) for p in ln], join=ROAD_JOIN)
    parts = rn.parts()
    n_tile = sum(len(ln) for ln in tile_lines)
    n_pts = sum(len(ln) for ln in road_lines)
    wet_tile, wet = HD.wet_ends(tile_lines, rivers), HD.wet_ends(road_lines, rivers)
    log(f"roads: {len(tile_lines)} pieces of tile road over {len(main)} hexes ({n_tile:,} points) joined into "
        f"{len(road_lines)} roads ({n_pts:,} points; {len(rn.points):,} network points), {len(parts)} network "
        f"piece(s); road ends over a river: {len(wet)} (the tile pieces': {len(wet_tile)})")
    if len(parts) != 1:
        raise SystemExit("the road network isn't one piece")
    if wet:
        log(f"roads: ends over a river (a bridge there ends in the water): {[tuple(map(round, p)) for p in wet]}")
    off_net = [nm for nm, keys in plan.towns.items() if not any(k in main for k in keys)]
    if off_net:
        log(f"roads: towns off the network: {off_net}")

    # --- HQs, depots ---
    cx_m, cy_m = W / 2, H / 2
    hqs = []
    for team, seats in placement.TEAMS.items():
        for place, (name, (item, _p)) in enumerate(seats, start=1):
            k = plan.hq_hexes.get(name)
            if k is None:
                raise SystemExit(f"no hex for {name}'s HQ")
            x, y = HD.hq_spot(plan.hexes[k], tiles,
                              lambda x_, y_: bool(at_r(reach_r, x_, y_)) and not at_r(wet_near, x_, y_))
            hqs.append(placement.HQ(team, place, name, item, float(x), float(y),
                                    float(math.atan2(cy_m - y, cx_m - x))))
            log(f"HQ team {team} place {place}: {name} at ({x:.0f}, {y:.0f}) on hex {k}")
    hq_xy = [(q.x, q.y) for q in hqs]

    def ok_depot(x, y):
        return (0 < x < W and 0 < y < H and at_r(reach_r, x, y) and not at_r(wet_near, x, y)
                and at_r(slope_r, x, y) < 9.0 and at_r(h, x, y) > 0.8
                and min(math.hypot(x - a, y - b) for a, b in hq_xy) > 150 * C.M)
    depots = HD.depots(plan, tiles, main, ok_depot, hq_xy, log)

    # --- terrain.toml ---
    cx, cy, r = bigmap.whole_map_reach(W, H)
    square = {"shape": "square", "edge": "hard"}
    level0 = max(facts.middle, sea_z + presets.LAND_OVER_SEA)
    strokes = [Stroke("level", cx, cy, r, level=level0, **square),
               Stroke("drain", cx, cy, r, **square),
               Stroke("paint", cx, cy, r, colour=COAT_COLOUR, **square),
               # (a hair past the map's edge: a square leaves out its own boundary, and the map's edge points kept
               # the level stroke's 25 m, a wall round the map; 64 units move the heightmap by at most 0.25 m)
               # (grown by one factor both ways: the area picture's pixels must stay square, relief.py)
               Stroke("relief", W / 2, H / 2, H / 2 * RELIEF_GROW, level=sea_z + lo * C.M,
                      level2=sea_z + hi * C.M, weight=1.0, shape="square", edge="none", length=W / 2 * RELIEF_GROW,
                      relief="europa"),
               Stroke("water", cx, cy, r, level=sea_z, block=False, shape="square", edge="hard")]
    river_strokes = RV.water_strokes(rivers, sea_z)
    strokes += river_strokes
    n_stamps = 0
    mtn = []
    if not args.no_stamps:
        st = HD.stamps(plan, tiles, land, prep.lc, log)
        strokes += st
        n_stamps = len(st)
        mtn = HD.mountain_strokes(plan, areas)   # over the stamps: the mountains' rock and snow
        strokes += mtn
    bed = bed_strokes(rivers)      # over the stamps: the river hexes' are on their land only, so this is the bed
    strokes += bed
    emit.write(folder / "terrain.toml", strokes_toml(strokes, "Europe (Ode to Joy v2), generated by generator/"
                                                    "build_v2.py: the relief, the sea, the big rivers as water, every "
                                                    "land hex stamped with its D-Day tile's own picture, rock and snow "
                                                    "on the mountains."))
    n_rock = sum(1 for s in mtn if s.texture == HD.ROCK_TEXTURE)
    log(f"terrain: {len(strokes):,} strokes ({len(river_strokes)} river water, {n_stamps:,} hex stamps, "
        f"{n_rock:,} mountain rock, {len(mtn) - n_rock:,} snow, {len(bed):,} river bed)")

    # --- roads.toml ---
    roads = [Road([tuple(map(float, p)) for p in ln], ROAD_JOIN, False, True) for ln in road_lines]
    emit.write(folder / "roads.toml", roads_toml(roads,
                                                 "The road network (supply routes): the asphalt of D-Day's road and "
                                                 "town tiles as laid (generator/europa/hexplan.py), drawn by the tiles "
                                                 "themselves; a bridge where one crosses a river.",
                                                 TakeOut(True, True)))

    # --- scenario.toml ---
    removes = [Remove(scen, i, k) for i, k in facts.items if k != "StartingPoint"]
    moves, starts = [], []
    for q in hqs:
        if q.item is not None:
            moves.append(Move(scen, q.item, "StartingPoint", q.x, q.y))
        else:
            starts.append(Start(scen, q.team, q.x, q.y, place=q.place, rotation=q.rotation))
    for k, item in enumerate(placement.UNSEATED):   # their start dots merge with a seated HQ's
        q = hqs[k % len(hqs)]
        moves.append(Move(scen, item, "StartingPoint", q.x + 1500.0, q.y + 1500.0))
    spawns = [Spawn(scen, "DalleBatimentDepot", x, y, rotation=float(rot), trucks=placement.TRUCKS)
              for x, y, rot in depots]
    g2 = geo.Grid(2250, 1500)
    land2 = BM.resize(land, g2.rows, g2.cols)
    sec2 = BM.cached("v2_sectors_2km", lambda: SEC.make(g2, land2)[0])
    sec_rows, sec_labels = BM.sector_areas(sec2, scen)
    emit.write(folder / "scenario.toml", scenario_toml(
        moves, starts, spawns, removes, "Europe (Ode to Joy v2): 8 HQs in capitals (4 v 4), supply depots beside "
        "the roads, the sectors the larger countries and regions of small ones.",
        Sectors(no_sectors=(scen,), paints=tuple(sec_rows))))

    # --- places.toml + names ---
    text_rows, places = [], []
    props = {f["properties"].get("NAME_EN") or f["properties"].get("NAME"): f["properties"]
             for f in geo.load("ne_10m_populated_places")}
    towns = [t for t in prep.towns if t.name_en in plan.towns]
    for i, t in enumerate(towns, start=1):
        keys = plan.towns[t.name_en]
        tx = float(np.mean([plan.hexes[k].x for k in keys]))
        ty = float(np.mean([plan.hexes[k].y for k in keys]))
        key = f"EU{i:04d}"
        text_rows.append({"key": f"europa.town.{i}", "game_key": key,
                          **emit.names_of(props.get(t.name_en, {}), t.name_en)})
        places.append(Place(scen, "LabelVille", tx, ty + 40 * C.M, text=key))
    for n_, (lx, ly) in sec_labels.items():
        sid, names, _members = SECTORS[n_]
        key = f"EUS{n_:03d}"
        text_rows.append({"key": f"europa.sector.{sid.lower()}", "game_key": key,
                          **{k: v.upper() for k, v in names.items()}})
        places.append(Place(scen, "LabelMontagne", float(lx), float(ly), text=key))
    for i, (name, de, lon, lat) in enumerate(BM._ranges(), start=1):
        x, y = P.lonlat_to_map(lon, lat)
        if 0 < x < W and 0 < y < H:
            key = f"EUM{i:03d}"
            text_rows.append({"key": f"europa.range.{i}", "game_key": key, "us": name, "ger": de})
            places.append(Place(scen, "LabelMontagne", float(x), float(y), text=key))
    emit.write(folder / "places.toml", places_toml(places, "Town, country and mountain names "
                                                           "(text/europa.ville_multi.csv)."))
    emit.write(mod / "text" / "europa.ville_multi.csv", emit.text_csv(text_rows))

    # --- scenery.toml ---
    wx, wy, wr = presets.whole_map(facts)
    erase = EraseArea(wx, wy, min(ERASE_MAX, wr), (), erase_types(facts), shape="square")
    sections = []
    if not args.no_scenery:
        dry = {m: to_water >= m for m in (HD.CLUMP_SHORE_M, 20.0, 42.0)}
        dry = {12: dry[HD.CLUMP_SHORE_M], 20: dry[20.0], 42: dry[42.0]}
        clumps = HD.clump_spots(plan, dry, rivers, slope_r, elev_r, areas)
        sections = HD.sections(plan, clumps)
        lv = HD.small_levels().get("levels")
        log(f"scenery: {len(sections)} D-Day blocks placed by reference, "
            f"{sum(len(s.places) for s in sections):,} places ({len(clumps):,} small blocks off the tiles, "
            + (f"levels {lv:#x}: not drawn from far" if lv is not None else "drawn at every level: the engine's "
               "SectionArea has no levels") + ")")
        _log_objects(plan, clumps, sections)
    emit.write(folder / "scenery.toml", objects_toml([], "Everything of D-Day's erased (type by type); Europe laid "
                                                    "with D-Day's own hex tiles, placed by reference.", [erase])
               + "\n" + sections_toml(sections))

    # --- cover.toml: D-Day's own hiding (in forest) and blocked ground under every tile, one picture of the map ---
    if not args.no_scenery:
        pic = CO.cover_picture(plan, tiles, land & ~river_water, log)
        emit.write(folder / CO.PICTURE, CO.picture_png(pic))
        emit.write(folder / "cover.toml", CO.cover_toml(
            "Where units hide (the cover layer: in forest) and what stops sight and direct fire (the blocked layer), "
            "both as D-Day has them under each of its tiles laid here, a wood no tile covers (a mountain forest, a "
            "wooded coast or river hex) in forest all over, nothing on the water: "
            f"{CO.PICTURE}, one pixel a cell of the map's cover grid (a pixel's value "
            "the cell's bits: 8 in forest, 4 blocked), made by generator/europa/collision.py."))
        log("cover: in forest / blocked over the hexes (D-Day under the same tiles): " + ", ".join(
            f"{what} {n:,} hexes {f:.0%} / {b:.0%}" + (f" ({fd:.0%} / {bd:.0%})" if fd is not None else "")
            for what, (n, f, b, fd, bd) in CO.cover_shares(pic, plan, tiles).items()))

    # --- movement.toml: the sea, the lakes and the rivers kept from ground units; woods closed to vehicles; towns
    # solid, each in a local map of its own ---
    from rusemod.nav import Block
    blocked = seablocks.blocked_water(land, reach_r, px_m)
    zones = seablocks.circles(blocked, px_m)
    from scipy import ndimage as _nd
    _open = ~land & ~blocked & (_nd.distance_transform_edt(~land) * px_m > 2 * seablocks.SURF_M)
    log(f"movement: sea and lakes left to units farther than {2 * seablocks.SURF_M:.0f} m from land: "
        f"{_open.sum() / max(1, (~land).sum()):.2%} of the water")
    # no gap at the bridges: the build opens each bridge's deck after the mod's blocks (build.py: "the bridges'
    # decks opened to units, after the blocks"); a gap was wider than the deck and let units into the river beside
    # it (review 2026-11-07)
    over = HD.crossings(road_lines, rivers)
    # (the blocks off a river's own line, past its mouth and between its pieces, keep off the roads: no bridge
    # stands there, and one over a road cut it for 80 m, 2026-11-08)
    river_blocks = RV.blocks(rivers, sea_zones=zones, roads=road_lines)
    blocks = [Block(float(x), float(y), float(rad)) for x, y, rad in zones] + river_blocks
    maps, samples = [], None
    if not args.no_scenery:
        def water_m(x, y):   # game metres from the nearest water, at many points at once
            return to_water[np.clip((np.asarray(y) / H * rows_r).astype(int), 0, rows_r - 1),
                            np.clip((np.asarray(x) / W * cols_r).astype(int), 0, cols_r - 1)]

        def sea(x, y):       # the sea and the lakes (not the rivers: their own blocks), at many points at once
            return ~land[np.clip((np.asarray(y) / H * rows_r).astype(int), 0, rows_r - 1),
                         np.clip((np.asarray(x) / W * cols_r).astype(int), 0, cols_r - 1)]

        def by_river(x, y):  # within 10 m of a river's water, at many points at once
            return wet_near[np.clip((np.asarray(y) / H * rows_r).astype(int), 0, rows_r - 1),
                            np.clip((np.asarray(x) / W * cols_r).astype(int), 0, cols_r - 1)]
        samples = CO.dday_samples({hx.tile for hx in plan.hexes.values() if hx.town is not None}, CO.WOOD_TILES, log)
        approaches = [p for _end, pts in CO.bridge_ends(road_lines, rivers) for p in pts]
        discs = CO.town_discs(plan, over, hq_xy + [(x, y) for x, y, _r in depots], approaches, log)
        forests = CO.wood_tiles(samples)
        woods = CO.wood_blocks(plan, CO.wood_discs(samples, forests), discs)
        keep_open = hq_xy + [(x, y) for x, y, _r in depots] + approaches
        rock = CO.hex_blocks(plan, lambda hx: hx.cls == "rock", discs, keep_open)          # closed to vehicles
        whole = CO.hex_blocks(plan, CO.whole_cover, discs, keep_open)                      # closed to vehicles
        all_roads = CO.tile_roads(plan, tiles) + list(road_lines)
        wood_lanes = CO.lanes(all_roads, woods + whole + rock, water_m)
        clearings = CO.wood_opens(plan, CO.wood_clearings(samples, forests), woods, water_m)
        maps = CO.local_maps(plan, tiles, samples, discs, log, water=sea, roads=road_lines, near_river=by_river)
        rest, rest_lanes = CO.town_rest(plan, tiles, samples, discs, water_m, road_lines)
        tracks = CO.wood_tracks([(b.x, b.y, b.radius) for b in blocks] + rest, woods + whole + rock,
                                wood_lanes + rest_lanes, water_m, discs, log)
        blocks += ([Block(x, y, rad, "vehicles") for x, y, rad in woods + whole + rock]
                   + [Block(x, y, rad) for x, y, rad in rest]
                   + [Block(x, y, rad, "vehicles", True) for x, y, rad in wood_lanes + clearings + tracks]
                   + [Block(x, y, rad, "all", True) for x, y, rad in rest_lanes])
        log(f"movement: the woods closed to vehicles by {len(woods):,} blocks ({len(forests)} forest "
            f"tiles) and {len(whole):,} whole wooded hexes no tile covers, the mountains' rock closed to vehicles "
            f"({len(rock):,} hexes), {len(wood_lanes):,} opens along "
            f"the roads through them and {len(clearings):,} over D-Day's clearings in them, {len(tracks):,} along "
            f"tracks to the ground they cut off; the towns' ground no owner "
            f"holds closed by {len(rest):,} blocks with {len(rest_lanes):,} opens along their roads")
    emit.write(folder / "movement.toml",
               blocks_toml(blocks, "The sea and the lakes (along a simpler coast than the one drawn, on past the "
                                   "map's edge: generator/europa/seablocks.py) and the big rivers kept from ground "
                                   "units (the build opens each road's bridge deck over them); D-Day's forest tiles "
                                   "closed to vehicles, its clearings in them, the roads through them and tracks to "
                                   "the ground they would cut off open; the "
                                   "bits of town no local map holds (by a bridge, an HQ, a depot) closed but for their "
                                   "roads. Then each town's local map: D-Day's own walkability under its tiles, the "
                                   "sea and the lakes in it closed (generator/europa/collision.py).") + "\n"
               + CO.local_maps_toml(maps))
    log(f"movement: {len(zones):,} blocks over the sea and the lakes, {len(river_blocks):,} along the rivers "
        f"({len(over)} road points over a river, crossed by the build's bridges); {len(blocks):,} blocks and opens in "
        f"all, {len(maps)} local maps")

    # --- map.toml, pictures, mod.toml ---
    pics = presets.preset_pictures("blank_terrain")
    emit.write(folder / presets.PICTURE, BM._menu_picture(h) or pics[presets.PICTURE])
    emit.write(folder / presets.WIDE_PICTURE, pics[presets.WIDE_PICTURE])
    spec = newmap.NewMap(dday.PACK, dict(C.NAME), None, presets.PICTURE, presets.WIDE_PICTURE, True, "generated",
                         "terrain", C.CELLS, decor_sets=(), movement_pitch=C.MOVEMENT_PITCH_M,
                         movement_least=C.MOVEMENT_LEAST_M)
    emit.write(folder / "map.toml", newmap.map_toml(spec, C.PLAYERS, f"Europe (Ode to Joy v2): a new map of "
                                                    f"{C.CELLS[0]} x {C.CELLS[1]} cells, started blank on D-Day."))
    emit.write(mod / "mod.toml", emit.mod_toml())
    emit.write(mod / "CREDITS.toml", emit.CREDITS)
    for line in emit.check(mod, folder):
        log(line)
    log(f"mod written: {mod}")
    try:
        _preview(plan, tiles, road_lines, rivers, hqs, depots, sec_rows, h)
        log(f"preview: {C.BUILD / 'v2_preview.png'}")
    except Exception as exc:   # (a preview is never worth failing the build for)
        log(f"preview left out: {exc}")

    if args.movement_check and samples is not None:
        got = CO.check(blocks, maps, plan, tiles, samples,
                       {"HQs": hq_xy, "depots": [(x, y) for x, y, _r in depots]}, CO.bridge_ends(road_lines, rivers),
                       log, roads=roads, rivers=rivers)
        if not got["ok"]:
            return 3

    if args.check or args.instance:
        from rusemod.build import build_and_write, build_cache, load_mod
        lines = []

        def say(line):
            lines.append(str(line))
            print(f"[{time.time() - T0:7.1f}s] {line}", flush=True)
        result = build_and_write(C.GAME, [load_mod(mod)], cache=build_cache(), say=say,
                                 instance=Path(args.instance) if args.instance else None, signature=False)
        (C.BUILD / "v2_build_log.txt").write_text("\n".join(lines), encoding="utf-8")
        log(f"build: {len(result.errors)} error(s)")
        return 2 if result.errors else 0
    return 0


CLASS_RGB = {"farm": (118, 140, 70), "forest": (52, 84, 44), "marsh": (96, 112, 84), "mforest": (38, 66, 48),
             "rock": (140, 132, 122)}


def _preview(plan, tiles, road_lines, rivers, hqs, depots, sec_rows, h) -> None:
    """build/v2_preview.png: the hex plan from above (3000 x 2000): tiles by class, towns, roads, rivers, depots."""
    from PIL import ImageDraw, ImageFont
    PW, PH = 3000, 2000
    sx, sy = PW / C.MAP_W, PH / C.MAP_H
    hh = BM.resize(h, PH, PW)
    img = Image.new("RGB", (PW, PH), (40, 70, 110))
    d = ImageDraw.Draw(img)
    forest = set(T.FOREST) | set(T.FOREST_ROADS)
    for _k, hx in plan.hexes.items():
        if hx.kind == HP.WATER:
            continue
        if hx.town is not None:
            col = (150, 60, 50)
        elif hx.tile is None and hx.cls in HD.MOUNTAIN:
            col = CLASS_RGB[hx.cls]
        elif hx.tile is None:
            col = (150, 160, 110)
        elif hx.tile in forest:
            col = CLASS_RGB["forest"]
        elif hx.tile in T.MARSH:
            col = CLASS_RGB["marsh"]
        else:
            col = CLASS_RGB["farm"]
        d.polygon([(x * sx, y * sy) for x, y in T.corners(hx.x, hx.y)], fill=col, outline=(70, 80, 60))
    sea = hh < 0
    arr = np.asarray(img).copy()
    arr[sea & (arr.sum(-1) > 400)] = (40, 70, 110)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    for rv in rivers:
        d.line([(x * sx, y * sy) for x, y in rv.pts], fill=(70, 120, 200), width=2)
    for ln in road_lines:
        d.line([(x * sx, y * sy) for x, y in ln], fill=(235, 225, 190), width=1)
    for r in sec_rows:
        pts = [(x * sx, y * sy) for x, y in r.points]
        d.line(pts + pts[:1], fill=(255, 255, 255), width=1)
    for x, y, _rot in depots:
        d.rectangle([x * sx - 3, y * sy - 3, x * sx + 3, y * sy + 3], fill=(250, 200, 30), outline=(0, 0, 0))
    try:
        font = ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for q in hqs:
        x, y = q.x * sx, q.y * sy
        col = (40, 110, 230) if q.team == 1 else (220, 50, 40)
        d.polygon([(x, y - 14), (x + 12, y + 8), (x - 12, y + 8)], fill=col, outline=(255, 255, 255))
        d.text((x + 14, y + 2), f"HQ {q.town}", fill=col, font=font, stroke_width=2, stroke_fill=(255, 255, 255))
    img.save(C.BUILD / "v2_preview.png")
    img.resize((1500, 1000), Image.LANCZOS).save(C.BUILD / "v2_preview_small.png")


if __name__ == "__main__":
    sys.exit(main())
