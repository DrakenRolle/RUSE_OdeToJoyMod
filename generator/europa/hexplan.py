"""Europe laid out on D-Day's own hex lattice (v2): which D-Day tile, turned how, goes on every hex of the map.

  - every site of the lattice whose hex lies wholly on the map is looked at: dry (every relief sample inside it on
    land, none by a river), on the coast or a river (some of 13 points dry), or water;
  - towns: each of the ~60 towns is one of D-Day's own town clusters (its town hexes as D-Day places them, the whole
    cluster turned in 60 degree steps), on dry hexes; the road edges its tiles leave by outward are its ports;
  - roads: a Steiner tree over the hex graph (dry and river hexes; a river hex costs more: a bridge) joining every
    town port and every HQ; each hex on it gets a D-Day road tile whose road leaves by exactly the edges the tree
    uses, so the tree never gives a hex a set of edges D-Day has no dry road tile for (route());
  - every other dry hex a tile of its land class (farm, forest, marsh), turned at random in 60 degree steps;
  - mountain hexes (class "rock" above the tree line, "mforest" on steep or high ground: classify()) no tile, like
    the coast's: D-Day has no mountain tile (its fields and villages stood on the Alps' slopes, review 2026-11-07),
    so hexdress dresses them by small blocks; a road through one takes D-Day's forest road tiles where they fit;
    towns keep off them where they can, and roads go round them (route());
  - coast and river hexes: D-Day's small clumps (meadow plants) by reference where they stand dry, and the picture of
    a meadow tile painted on their land only.
"""
from __future__ import annotations

import heapq
import itertools
import math
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from . import ddaytiles as T

DRY, COAST, WATER, RIVER = "dry", "coast", "water", "river"
SAMPLE_FRAC = (0.0, 0.55, 0.95)        # rings sampled: the middle, half way, by the edge
RIVER_COST = 6.0                       # a road through a river hex (a bridge) costs this many hexes
COAST_COST = 1.5                       # a road along the coast: its tile's edge may stand in the water
FOREST_COST = 1.6
MFOREST_COST = 1.8                     # a road through a mountain forest hex costs this many times more (instead of
                                       # FOREST_COST), and through a rock hex ROCK_COST times: at 1.6 and a height
                                       # cost of 0.08 per metre the tree laid 85 road hexes over mountains (the look
                                       # investigation, 2026-11-07), now 69; even at 10 times it lays 53 (the passes
                                       # the Alps, the Balkans and Anatolia leave it)
ROCK_COST = 3.0
SLOPE_COST = 0.15                      # per game metre of height difference between neighbours (0.08 added +0.47 per
                                       # mountain step at the median, too little to send a road round a ridge)
TOWN_RANK_CLUSTER = {0: (2, 27, 11, 3), 1: (2, 27, 11, 3), 2: (1, 4), 3: (28, 29)}
SMALL_CLUSTERS = ((1, 4), (12, 7), (28, 29))
TOWN_FAR_RING = 6                      # a town of one hex as far as this many hexes from its real place, where no town
                                       # fits nearer (Athens and Stockholm: their coasts' and islands' hexes all hold a
                                       # little water, review 2026-11-07, so none within 3 is dry)

# Mountain hexes (classify). A playtest found the mountains dressed as farmland: fields and villages on steep slopes,
# no rock (review 2026-11-07); the rule is the one the look investigation drew on the rule map (rule_map2.png):
#   rock:    mean real elevation >= the tree line - ROCK_UNDER_TREE_LINE_M, and mean slope >= the rock slope;
#   mforest: mean slope >= the steep slope, or mean real elevation >= MFOREST_HIGH_M and mean slope >= the high slope.
# The slopes are the hex's mean slope in game degrees after a SLOPE_BOX box over the relief (25 m: the scale of a
# D-Day field, not the relief's sample-to-sample roughness). The relief is being re-made (taller, its small roughness
# tamed: relief.make), so the three slopes are not degrees but percentiles of the dry hexes' mean slopes: on the
# relief built 2026-11-07 they come to the investigation's 8, 10 and 14 degrees (73.5 %, 79.6 %, 90.0 %); on the
# proposed one (the relief investigation's p23.py: Mont Blanc 191 m) to 8.6, 10.7 and 15.3 degrees, and 726 of its
# 810 mountain hexes are among the built relief's 824 (by a fixed 14 degrees there, 12 % more hexes would be mountain
# forest: its large forms are steeper, but less of a hex's ground is over 20 degrees, where Italie lays no crops, at
# the same mean slope: 30 % at 14-16 degrees against 45 % on the built relief). The elevations are real metres, so
# they hold whatever the relief.
SLOPE_BOX = 5                          # relief samples (5 m each) the slope is taken over
SHORE_SKIP_M = 20.0                    # game metres of land by the sea or a lake the slope leaves out (with them, 430
                                       # coast hexes were mountain forest, their mean slope 18 degrees, 16 without)
ROCK_SLOPE_PCT = 73.5
HIGH_SLOPE_PCT = 79.6
STEEP_SLOPE_PCT = 90.0
TREE_LINE_M = 2000.0                   # real metres at TREE_LINE_LAT, TREE_LINE_PER_DEG lower each degree north
TREE_LINE_LAT = 46.0                   # (Alps 2,000 m, Tatra 1,500, Norway ~1,000, Pyrenees and Balkans ~2,200)
TREE_LINE_PER_DEG = 60.0
ROCK_UNDER_TREE_LINE_M = 250.0         # a hex's mean under the tree line: its peaks and ridges are above it
MFOREST_HIGH_M = 700.0
MOUNTAIN = ("rock", "mforest")
WOODED = ("forest", "mforest", "rock")  # classes whose roads take D-Day's forest road tiles where the set fits (above
                                        # the tree line too: their spruces and boulders are nearer the rock than a
                                        # farm road tile's fields and farms)
ELEV_FILE = C.BUILD / "elev_1km.npy"    # the real elevation classify falls back on (build_map.py's cache)


def tree_line_m(lat) -> float:
    """The tree line in real metres at latitude `lat` (degrees)."""
    return TREE_LINE_M - TREE_LINE_PER_DEG * (lat - TREE_LINE_LAT)


def _h(*v) -> int:
    return zlib.crc32(repr(v).encode())


@dataclass
class Hex:
    i: int
    j: int
    x: float
    y: float
    kind: str = WATER
    cls: str = "farm"
    tile: int | None = None
    turn: int = 0
    road: set = field(default_factory=set)     # world edges a road leaves by
    town: str | None = None
    hq: bool = False
    depot: bool = False
    centre_dry: bool = False
    causeway: bool = False
    slope: float = 0.0                         # mean slope of its land, game degrees (classify's measure)
    elev: float = 0.0                          # mean real elevation of its land, metres


@dataclass
class Plan:
    hexes: dict                    # (i, j) -> Hex
    towns: dict                    # town name -> [(i, j), ...] its hexes
    ports: dict                    # town name -> [((i, j), edge), ...]
    hq_hexes: dict                 # town name -> (i, j)
    notes: list


def _raster_at(a: np.ndarray, x, y):
    rows, cols = a.shape
    r = np.clip((np.asarray(y) / C.MAP_H * rows).astype(int), 0, rows - 1)
    c = np.clip((np.asarray(x) / C.MAP_W * cols).astype(int), 0, cols - 1)
    return a[r, c]


def _samples(x: float, y: float) -> np.ndarray:
    pts = [(x, y)]
    for f in SAMPLE_FRAC[1:]:
        for k in range(6):
            a = math.radians(60 * k)
            pts.append((x + f * T.HEX_RC * math.cos(a), y + f * T.HEX_RC * math.sin(a)))
            a2 = math.radians(30 + 60 * k)
            pts.append((x + f * T.HEX_R * math.cos(a2), y + f * T.HEX_R * math.sin(a2)))
    return np.asarray(pts)


def lattice() -> dict:
    """Every site whose hex lies wholly on the map."""
    out = {}
    jmax = int(C.MAP_W / T.BJ[0]) + 2
    for j in range(-1, jmax):
        x = T.ORIGIN[0] + j * T.BJ[0]
        if x - T.HEX_RC < 0 or x + T.HEX_RC > C.MAP_W:
            continue
        i0 = int((0 - T.ORIGIN[1] - j * T.BJ[1]) / T.BI[1]) - 2
        i1 = int((C.MAP_H - T.ORIGIN[1] - j * T.BJ[1]) / T.BI[1]) + 2
        for i in range(i0, i1 + 1):
            sx, sy = T.site(i, j)
            if sy - T.HEX_R < 0 or sy + T.HEX_R > C.MAP_H:
                continue
            out[(i, j)] = Hex(i, j, sx, sy)
    return out


def hex_path(a: tuple, b: tuple, extend_hex: float = 1.0) -> list:
    """The chain of neighbouring lattice sites along the line a -> b (map units), extended `extend_hex` hexes past
    either end: each next site a neighbour of the last, the one nearer the line where the line runs past a corner."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.hypot(*d))
    u = d / max(L, 1e-9)
    a2, b2 = a - u * extend_hex * T.HEX_A, b + u * extend_hex * T.HEX_A
    n = max(2, int(np.hypot(*(b2 - a2)) / (10.0 * C.M)))
    out = []

    def off(k):
        x, y = T.site(*k)
        return abs((x - a[0]) * u[1] - (y - a[1]) * u[0])
    for t in np.linspace(0.0, 1.0, n):
        k = T.site_of(*(a2 + t * (b2 - a2)))
        if out and k == out[-1]:
            continue
        if out and (k[0] - out[-1][0], k[1] - out[-1][1]) not in T.NEIGHBOUR.values():
            last = out[-1]
            mids = [(last[0] + di, last[1] + dj) for di, dj in T.NEIGHBOUR.values()
                    if (k[0] - last[0] - di, k[1] - last[1] - dj) in T.NEIGHBOUR.values()]
            if mids:
                out.append(min(mids, key=off))
        out.append(k)
    return out


def causeway_chains() -> list[tuple[str, list]]:
    """Every causeway (config.CAUSEWAYS) as a chain of whole hexes from shore to shore: relief.land_fraction makes
    them land, so a D-Day road tile fits on each (a strip narrower than a hex fits none)."""
    from . import relief
    return [(name, hex_path(line[0], line[-1])) for name, line, _w in relief.causeway_lines()]


def _inside(hx, shape: tuple) -> tuple[slice, slice, np.ndarray]:
    """The raster samples (a raster of `shape` over the whole map) whose centres lie inside hx's hexagon: the window
    round it and the mask of the window's samples within all six edges."""
    rows, cols = shape
    pw, ph = C.MAP_W / cols, C.MAP_H / rows
    c0, c1 = max(0, int((hx.x - T.HEX_RC) / pw)), min(cols, int((hx.x + T.HEX_RC) / pw) + 1)
    r0, r1 = max(0, int((hx.y - T.HEX_R) / ph)), min(rows, int((hx.y + T.HEX_R) / ph) + 1)
    X = (np.arange(c0, c1) + 0.5) * pw - hx.x
    Y = ((np.arange(r0, r1) + 0.5) * ph - hx.y)[:, None]
    inside = np.ones((r1 - r0, c1 - c0), bool)
    for e in range(3):                     # (edges e and e + 3 face each other: one test holds both)
        a = math.radians(30 + 60 * e)
        inside &= np.abs(X * math.cos(a) + Y * math.sin(a)) <= T.HEX_R
    return slice(r0, r1), slice(c0, c1), inside


def _real_elev(shape: tuple) -> np.ndarray:
    """build/elev_1km.npy (real metres over the frame, north row first) resized to a raster of `shape`."""
    from PIL import Image
    e = np.load(ELEV_FILE).astype(np.float32)
    return np.asarray(Image.fromarray(e, "F").resize((shape[1], shape[0]), Image.BILINEAR))


def classify(hexes: dict, land: np.ndarray, river_near: np.ndarray, lc: np.ndarray, slope: np.ndarray,
             elev: np.ndarray | None = None) -> dict:
    """Each hex's kind: dry only if every relief sample inside its hexagon is land and none is by a river (13 points
    missed the lakes, inlets and ponds between them: Rome's, Bern's and Tirana's houses stood in the water, review
    2026-11-07); a river hex if a river comes near any of it; otherwise the 13 points tell the coast (some on land)
    from the water.

    Its class: a land hex is "rock" or "mforest" by the mountain rule (the notes above SLOPE_BOX; its mean slope and
    real elevation over its land away from the rivers and the shore are kept in hx.slope and hx.elev), else "forest"
    where trees cover half its 13 points, "marsh" where wetland or water 40 %, else "farm". `slope`: the relief's rise
    over run on the land's grid; `elev`: real metres on it (north row first), None for build/elev_1km.npy.

    Returns the rule's slopes in game degrees ({"rock", "high", "steep"}), for the log."""
    from scipy import ndimage
    from . import landcover as L
    from . import project as P
    if elev is None:
        elev = _real_elev(land.shape)
    elif elev.shape != land.shape:
        from PIL import Image
        elev = np.asarray(Image.fromarray(elev.astype(np.float32), "F").resize((land.shape[1], land.shape[0]),
                                                                              Image.BILINEAR))
    deg = np.degrees(np.arctan(np.asarray(slope, dtype=np.float32)))
    inland = ndimage.distance_transform_edt(land) > SHORE_SKIP_M / ((C.MAP_W / C.M) / land.shape[1])
    for hx in hexes.values():
        s = _samples(hx.x, hx.y)
        dry = _raster_at(land, s[:, 0], s[:, 1])
        wet_river = _raster_at(river_near, s[:, 0], s[:, 1])
        hx.centre_dry = bool(dry[0]) and not bool(wet_river[0])
        rs, cs, inside = _inside(hx, land.shape)
        all_land = bool(land[rs, cs][inside].all())
        by_river = bool(river_near[rs, cs][inside].any())
        if all_land and not by_river:
            hx.kind = DRY
        elif dry.any():
            hx.kind = RIVER if by_river else COAST
        else:
            hx.kind = WATER
        cl = _raster_at(lc, s[:, 0], s[:, 1])
        trees = np.isin(cl, (L.TREE, L.MANGROVE)).mean()
        wet = np.isin(cl, (L.WETLAND, L.WATER)).mean()
        hx.cls = "forest" if trees >= 0.5 else "marsh" if wet >= 0.4 else "farm"
        # its land away from the rivers and the shore (their carved beds and the relief's ramp down to the sea are
        # steep, and the slope's box reaches into the water: a valley hex or a flat shore isn't a mountain for them)
        ok = inside & land[rs, cs]
        for away in (~river_near[rs, cs] & inland[rs, cs], ~river_near[rs, cs]):
            if (ok & away).sum() >= 20:
                ok &= away
                break
        if hx.kind != WATER and ok.any():
            hx.slope = float(deg[rs, cs][ok].mean())
            hx.elev = float(np.maximum(elev[rs, cs][ok], 0.0).mean())
    dry_s = [hx.slope for hx in hexes.values() if hx.kind == DRY]
    if not dry_s:
        return {}
    rock_s, high_s, steep_s = (float(v) for v in np.percentile(dry_s, (ROCK_SLOPE_PCT, HIGH_SLOPE_PCT,
                                                                       STEEP_SLOPE_PCT)))
    on_land = [hx for hx in hexes.values() if hx.kind != WATER]
    _lon, lat = P.map_to_lonlat(np.array([hx.x for hx in on_land]), np.array([hx.y for hx in on_land]))
    for hx, la in zip(on_land, np.atleast_1d(lat)):
        if hx.elev >= tree_line_m(float(la)) - ROCK_UNDER_TREE_LINE_M and hx.slope >= rock_s:
            hx.cls = "rock"
        elif hx.slope >= steep_s or (hx.elev >= MFOREST_HIGH_M and hx.slope >= high_s):
            hx.cls = "mforest"
    return {"rock": rock_s, "high": high_s, "steep": steep_s}


def _cluster_shape(tiles: dict, members: tuple) -> list:
    """A D-Day town cluster as D-Day places it: [(member, dx, dy, turn)] about its first member (map units)."""
    pl = T.placements(members)
    first = pl[members[0]][0]
    out = []
    for m in members:
        x, y, t = pl[m][0]
        out.append((m, x - first[0], y - first[1], int(round(t / 60.0)) * 60 % 360))
    return out


def _passable(hx) -> bool:
    """Whether a road may run through this hex (route's test, before the roads are laid)."""
    return hx is not None and hx.town is None and (hx.kind in (DRY, RIVER) or (hx.kind == COAST and hx.centre_dry))


def _reach(hexes: dict, start, blocked=frozenset(), link_ok=None) -> set:
    if start not in hexes or not _passable(hexes[start]) or start in blocked:
        return set()
    seen, st = {start}, [start]
    while st:
        u = st.pop()
        for _e, v in _neighbours(u):
            if v not in seen and v not in blocked and _passable(hexes.get(v)) and \
                    (link_ok is None or link_ok(u, _e)):
                seen.add(v)
                st.append(v)
    return seen


def place_towns(hexes: dict, tiles: dict, towns: list, log=print, link_ok=None) -> tuple[dict, dict]:
    """Each town as one of D-Day's town clusters near its real place, on dry hexes no causeway uses, its exits
    leading onto the mainland's road graph and never walling a piece of it off (at this scale Zealand or Attica
    are a few hexes: a capital's 4 hexes could fill them). Where no cluster fits, a town of one hex (a town tile a
    road runs through); where none of that fits within 3 hexes, a town of one hex up to TOWN_FAR_RING hexes away;
    where none fits there either, the town is left out. All of that first on hexes off the mountains (no "rock" or
    "mforest": D-Day's towns stand on 0.1-1.4 degrees, ours stood on hexes of 8-23, review 2026-11-07), and only
    where nothing fits off them, the same again on them."""
    shapes = {c: _cluster_shape(tiles, c) for c in set(TOWN_RANK_CLUSTER.values()) | set(SMALL_CLUSTERS)}
    for tid in T.SINGLE_TOWNS:
        shapes[(tid,)] = [(tid, 0.0, 0.0, 0)]
    # the mainland: the biggest piece of the passable hexes
    seen: set = set()
    main: set = set()
    for k, hx in hexes.items():
        if k not in seen and _passable(hx):
            comp = _reach(hexes, k, link_ok=link_ok)
            seen |= comp
            if len(comp) > len(main):
                main = comp
    used: set = set()
    placed, ports = {}, {}

    def fit(t, tries, steep_ok: bool):
        """The first of `tries` that fits town t: (cells, pts, the mainland left), or None."""
        ai, aj = T.site_of(t.x, t.y)
        for members, rings in tries:
            shape = shapes[members]
            for ring in rings:
                cands = [(ai + di, aj + dj) for di in range(-ring, ring + 1) for dj in range(-ring, ring + 1)
                         if max(abs(di), abs(dj), abs(di + dj)) == ring]
                for anchor in cands:
                    if anchor not in hexes:
                        continue
                    ax, ay = hexes[anchor].x, hexes[anchor].y
                    for k in range((_h(t.name) % 6), (_h(t.name) % 6) + 6):
                        rot = (k % 6) * 60
                        cells = []
                        for m, dx, dy, turn in shape:
                            rx, ry = T.rotate(dx, dy, rot)
                            cells.append((T.site_of(ax + rx, ay + ry), m, (turn + rot) % 360))
                        keys = [c[0] for c in cells]
                        if len(set(keys)) != len(keys):
                            continue
                        if not all(k_ in hexes and hexes[k_].kind == DRY and k_ not in used
                                   and not hexes[k_].causeway and (steep_ok or hexes[k_].cls not in MOUNTAIN)
                                   for k_ in keys):
                            continue
                        pts = []
                        for key, m, turn in cells:
                            for e in tiles[m].world_edges(turn):
                                di, dj = T.NEIGHBOUR[e]
                                nb = (key[0] + di, key[1] + dj)
                                if nb not in keys:
                                    pts.append((key, e))
                        ks = set(keys)
                        outs = {(key[0] + T.NEIGHBOUR[e][0], key[1] + T.NEIGHBOUR[e][1]) for key, e in pts
                                if link_ok is None or link_ok(key, e)}
                        doors = [o for o in outs if o in main and o not in ks and _passable(hexes.get(o))]
                        if link_ok is not None:     # (a door the road can't leave by on dry ground is none)
                            doors = [o for o in doors if any(link_ok(o, e_) for e_, v_ in _neighbours(o)
                                                             if v_ in main and v_ not in ks)]
                        if not doors:
                            continue
                        # the mainland stays one piece without these hexes (all but a stray hex or two)
                        left = _reach(hexes, doors[0], ks, link_ok)
                        if len(left) < len(main) - len(ks) - 2:
                            continue
                        return cells, pts, left
        return None

    on_mountains = []
    for t in towns:
        rank = 1 if (t.capital and t.rank > 1) else t.rank
        options = [TOWN_RANK_CLUSTER[rank]] + [c for c in SMALL_CLUSTERS if c != TOWN_RANK_CLUSTER[rank]] + \
            [(tid,) for tid in T.SINGLE_TOWNS]
        tries = [(m, range(0, 4)) for m in options] + \
            [((tid,), range(4, TOWN_FAR_RING + 1)) for tid in T.SINGLE_TOWNS]
        got = fit(t, tries, False)
        if got is None:
            got = fit(t, tries, True)
            if got is not None:
                on_mountains.append(t.name_en)
        if got is None:
            log(f"towns: no room for {t.name_en}'s town tiles (an island no causeway joins, or no dry land near): "
                f"left out")
            continue
        cells, pts, main = got
        for key, m, turn in cells:
            hx = hexes[key]
            hx.tile, hx.turn, hx.town = m, turn, t.name_en
            used.add(key)
        placed[t.name_en] = [c[0] for c in cells]
        ports[t.name_en] = pts
    if on_mountains:
        log(f"towns: {', '.join(on_mountains)} on mountain hexes (none fits off them within {TOWN_FAR_RING} hexes)")
    return placed, ports


def _neighbours(key):
    for e, (di, dj) in T.NEIGHBOUR.items():
        yield e, (key[0] + di, key[1] + dj)


LINK_STEP_M = 4.0                      # a road's way from hex to hex sampled this often
BRIDGE_MOST_M = 60.0                   # a river crossed at most this far along the road (the build's bridges reach 83 m
                                       # bank to bank)
BRIDGE_MARGIN_M = 40.0                 # dry ground along the road either side of a river crossing (the build opens a
                                       # bridge only where units reach its ends: 62 m along the road, both links' worth)
BRIDGE_EDGE_M = 12.0                   # dry road between a river crossing and the edge middle: the two hexes' tiles
                                       # are two road pieces meeting there, and the build stretches a bridge 9 m onto
                                       # each bank but never past its piece's end (rusemod.bridges: BANK + half a
                                       # SAMPLE), so a crossing split at the edge left the Danube's bridge ending in
                                       # the water (review 2026-11-07). (40 m each side of the edge, the margin
                                       # asked first, left 23 of the 267 river links a 32-38 m river can take: none
                                       # but the narrowest crossings fit between it and the 40 m from the centres.)


PINCH_LEAST_M = 40.0                   # the movement's least circle (config.MOVEMENT_LEAST_M): ground no circle of it
                                       # fits in has no movement at all (bigmap.lattice, nav refill)
PINCH_RIVER_M = 18.5                   # the river blocks' reach from a river's centre line (rivers.BLOCK_M)
PINCH_SURF_M = 60.0                    # the sea blocks start this far out from the land (seablocks.SURF_M)


def pinched_ground(land: np.ndarray, river_water: np.ndarray) -> np.ndarray:
    """Dry ground the movement will have no circle on (north row first): every point no circle of PINCH_LEAST_M
    radius clear of the river and sea blocks covers. A meander's narrow inside is such ground: a road crossing a river
    twice 170 m apart round one (the Vistula by Warsaw) left both bridges with no ground within 62 m past an end, so
    the build closed them (v2_full3.log, 2026-11-07)."""
    from scipy import ndimage
    px = (C.MAP_W / C.M) / land.shape[1]
    off_land = ndimage.distance_transform_edt(~land) * px          # how far out into the water
    blocked = (off_land >= PINCH_SURF_M) | ndimage.binary_dilation(river_water, iterations=1)
    room = ndimage.distance_transform_edt(~blocked) * px             # to the nearest blocked point
    centres = room >= PINCH_LEAST_M                                  # where a least circle's middle fits
    covered = ndimage.distance_transform_edt(~centres) * px <= PINCH_LEAST_M
    return land & ~blocked & ~covered


def links(hexes: dict, land: np.ndarray, river_water: np.ndarray, pinched: np.ndarray | None = None):
    """`link_ok(u, e)`: whether a road may go from hex u across its edge e to the neighbour there, by its way centre
    -> edge middle -> centre: never over the sea or a lake (a road tile's asphalt over 80-160 m of sea left the
    build no bridge to put there, 2026-11-07), over a river at most once, at most BRIDGE_MOST_M of it, with
    BRIDGE_MARGIN_M of dry ground before and after and BRIDGE_EDGE_M between it and the edge middle (the crossing
    wholly on one hex's tile); never over `pinched` ground off the river (pinched_ground: no movement there)."""
    cache: dict = {}
    half_m = T.HEX_R / C.M                 # centre to edge middle, and edge middle to the neighbour's centre

    def link_ok(u, e) -> bool:
        di, dj = T.NEIGHBOUR[e]
        v = (u[0] + di, u[1] + dj)
        key = (u, e) if e < 3 else (v, e - 3)
        if key in cache:
            return cache[key]
        a, b = hexes.get(u), hexes.get(v)
        res = False
        if a is not None and b is not None:
            mx, my = T.edge_mid(a.x, a.y, e)
            pts, along = [], []
            for h_, ((x0, y0), (x1, y1)) in enumerate((((a.x, a.y), (mx, my)), ((mx, my), (b.x, b.y)))):
                n = max(1, int(math.hypot(x1 - x0, y1 - y0) / (LINK_STEP_M * C.M)))
                pts += [(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f) for f in np.arange(n) / n]
                along += [(h_ + f) * half_m for f in np.arange(n) / n]
            pts.append((b.x, b.y))
            along.append(2 * half_m)
            pts = np.asarray(pts)
            dry = _raster_at(land, pts[:, 0], pts[:, 1]).astype(bool)
            wet = _raster_at(river_water, pts[:, 0], pts[:, 1]).astype(bool)
            pin = (_raster_at(pinched, pts[:, 0], pts[:, 1]).astype(bool) & ~wet if pinched is not None
                   else np.zeros(len(pts), bool))
            if dry.all() and not pin.any():
                runs, k = [], 0
                while k < len(wet):
                    if wet[k]:
                        e2 = k
                        while e2 < len(wet) and wet[e2]:
                            e2 += 1
                        runs.append((k, e2))
                        k = e2
                    else:
                        k += 1
                if not runs:
                    res = True
                elif len(runs) == 1:
                    k0, k1 = runs[0]
                    res = ((k1 - k0) * LINK_STEP_M <= BRIDGE_MOST_M and k0 * LINK_STEP_M >= BRIDGE_MARGIN_M
                           and (len(wet) - k1) * LINK_STEP_M >= BRIDGE_MARGIN_M
                           and (along[k1 - 1] <= half_m - BRIDGE_EDGE_M or along[k0] >= half_m + BRIDGE_EDGE_M))
        cache[key] = res
        return res
    return link_ok


def road_sets(tiles: dict) -> tuple[frozenset, frozenset]:
    """The world edge sets a hex's roads may make, (on a farm or marsh hex, on a forest or mountain hex: WOODED):
    those D-Day has a dry road tile for. The sets only tiles standing in D-Day's rivers offer
    (ddaytiles.wet_only_sets) are none: their picture is a river bed (review 2026-11-07); until ddaytiles names them,
    every set of 4 roads counts as one (D-Day's crossroads of 4, tiles 124, 154, 208, 210 and 211, all stand in its
    water)."""
    by_set, by_forest = T.road_tiles(tiles), T.road_tiles(tiles, forest=True)
    wet_only = getattr(T, "wet_only_sets", None)
    if wet_only is not None:
        wet = set(wet_only(tiles))
    else:
        wet = {s for s in set(by_set) | set(by_forest) if len(s) >= 4}
    farm = frozenset(s for s in by_set if s not in wet)
    return farm, farm | frozenset(s for s in by_forest if s not in wet)


def _over_sea(tile, turn: int, hx, land: np.ndarray) -> float:
    """Game metres of a tile's road lines, turned and laid on hex hx, over the sea or a lake (sampled every 2 m)."""
    out = 0.0
    for ln in tile.roads:
        pts = np.asarray([T.rotate(px, py, turn) for px, py in ln]) + (hx.x, hx.y)
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0) / C.M
            n = max(1, int(seg / 2.0))
            f = (np.arange(n) + 0.5) / n
            out += seg / n * float((~_raster_at(land, x0 + (x1 - x0) * f, y0 + (y1 - y0) * f).astype(bool)).sum())
    return out


NO_ROADS = frozenset()
SHUT_COST = 20.0                       # a town exit given up (its tile's street ending at the hex edge) costs as much
                                       # as this many hexes more of road (at 8 the tree gave up 10 exits for shorter
                                       # roads, leaving 16 towns a street tile off the network; at 20 it gives up 1,
                                       # the one way past Damascus's bay into Amman's land)


def route(hexes: dict, terminals: list, height: dict, link_ok=None, allowed=None, fixed=None) -> tuple[list, set]:
    """A Steiner tree over the hex graph joining `terminals` (lists of hexes: any one of a list joins it), shortest
    path heuristic: grown from the first group, each time to the cheapest group not yet joined.

    `allowed(hex, edges)`: whether a hex may carry that set of roads: the tree never leaves a hex, passes through one
    or ends in one where its roads would make a set `allowed` refuses (D-Day has 4-road tiles only in its rivers,
    and none of 5 or 6: cutting the set down after the tree was made left town exits dead, review 2026-11-07).
    `fixed` ({hex: world edges}): the roads a hex outside a town carries into it (the town's exits); the hex keeps
    as many of them as it can with the tree's roads through it, the rest given up at SHUT_COST each, even one it
    kept before (so the tree may go on through a bay of a town's cluster, the one way into the land beyond it:
    Amman's past Damascus). A hex with exits is joined only by keeping one of them. `fixed` is cut down in place to
    the exits kept (where the tree never comes, the most of them the hex can carry as a dead end).

    Returns the tree's edges [(a, b)] (hex keys) and the indices of the terminal groups it joins."""
    fixed = fixed if fixed is not None else {}
    for k in list(fixed):
        fixed[k] = frozenset(fixed[k])
    cache: dict = {}

    def ok(k):
        return _passable(hexes.get(k))

    def fits(k, edges) -> bool:
        return not edges or allowed is None or allowed(k, frozenset(edges))

    def keep(k, way: frozenset):
        """The most of hex k's exits it can keep with these roads of the tree's, or None if it can't carry them."""
        if not fixed.get(k):
            return NO_ROADS if fits(k, way) else None
        key = (k, fixed[k], way)
        if key not in cache:
            r = sorted(key[1])
            cache[key] = next((frozenset(s) for n_ in range(len(r), -1, -1) for s in itertools.combinations(r, n_)
                               if fits(k, way | frozenset(s))), None)
        return cache[key]

    def cost(a, b):
        hb = hexes[b]
        c = 1.0 + SLOPE_COST * abs(height[a] - height[b])
        if hb.kind == RIVER:
            c += RIVER_COST
        elif hb.kind == COAST:
            c += COAST_COST
        if hb.cls == "forest":
            c *= FOREST_COST
        elif hb.cls == "mforest":
            c *= MFOREST_COST
        elif hb.cls == "rock":
            c *= ROCK_COST
        return c
    nbrs: dict = {}

    def steps(u) -> list:
        """[(edge, neighbour, cost)]: the ways a road may go on from hex u."""
        if u not in nbrs:
            nbrs[u] = [(e, v, cost(u, v)) for e, v in _neighbours(u)
                       if ok(v) and (link_ok is None or link_ok(u, e))]
        return nbrs[u]
    groups, gidx = [], []
    for n0, grp in enumerate(terminals):
        g = [k for k in grp if ok(k)]
        if g:
            groups.append(g)
            gidx.append(n0)
    if not groups:
        return [], set()
    reached = {gidx[0]}
    root = groups[0][0]
    tree_nodes = {root}
    ways = {root: frozenset()}         # a tree hex's roads of the tree's (its kept exits are fixed[hex])
    fixed[root] = keep(root, frozenset())
    edges = []
    left = list(zip(gidx[1:], groups[1:]))
    while left:
        on = [n for n, (_gi, g) in enumerate(left) if any(k in tree_nodes for k in g)]
        if on:                     # (a group the tree already passes through: joined as it stands)
            for n in reversed(on):
                reached.add(left.pop(n)[0])
            continue
        # a path's state: (hex, the edge it came in by; -1 at the tree it starts from), for whether the hex may
        # carry the way through it hangs on both its edges. A path may also cross the tree straight through a hex of
        # it (a crossroads of 4 where D-Day has a dry one and none of 3): the roads then make a loop.
        dist = {(k, -1): 0.0 for k in tree_nodes}
        prev = {}
        q = [(0.0, k, -1) for k in tree_nodes]
        heapq.heapify(q)
        goal = {k: n for n, (_gi, g) in enumerate(left) for k in g}
        hit = None
        while q:
            d, u, ein = heapq.heappop(q)
            if d > dist.get((u, ein), math.inf):
                continue
            base = ways.get(u, frozenset()) | ({ein} if ein >= 0 else frozenset())
            have = fixed.get(u, frozenset())
            if u in goal and u not in tree_nodes:
                s = keep(u, base)
                if s is not None and (s or not have):
                    hit = (u, ein)
                    break
            for e, v, c in steps(u):
                if e in base or e in have:
                    continue
                s = keep(u, base | {e})
                if s is None:
                    continue
                st = (v, (e + 3) % 6)
                nd = d + c + SHUT_COST * (len(have) - len(s))
                if nd < dist.get(st, math.inf):
                    dist[st], prev[st] = nd, (u, ein)
                    heapq.heappush(q, (nd, v, st[1]))
        if hit is None:            # none of the rest can be reached from here (islands): left out
            break
        path = [hit]
        while path[-1][1] >= 0:
            path.append(prev[path[-1]])
        path.reverse()             # from the tree to the goal: [(hex, edge in)]
        for i, (k, ein) in enumerate(path):
            way = ways.get(k, frozenset()) | ({ein} if ein >= 0 else frozenset()) \
                | ({(path[i + 1][1] + 3) % 6} if i + 1 < len(path) else frozenset())
            fixed[k] = keep(k, way)
            ways[k] = way
            tree_nodes.add(k)
            if i:
                edges.append((path[i - 1][0], k))
        n = goal[hit[0]]
        reached.add(left[n][0])
        left.pop(n)
    for k in fixed:
        if k not in tree_nodes:    # (exit hexes the tree never came to: dead ends)
            fixed[k] = keep(k, frozenset())
    for k in list(fixed):
        fixed[k] = set(fixed[k] or ())
    return edges, reached


def plan(land: np.ndarray, river_near: np.ndarray, lc: np.ndarray, height_m: np.ndarray, towns: list, hq_towns: list,
         river_water: np.ndarray | None = None,
         log=print, elev: np.ndarray | None = None) -> Plan:
    """The hex plan. `elev`: the real elevation in metres on the relief's grid (north row first; None: classify
    reads build/elev_1km.npy), for the mountain hexes' tree line."""
    from scipy import ndimage
    tiles = T.load(log)
    hexes = lattice()
    hs = ndimage.uniform_filter(height_m.astype(np.float64), SLOPE_BOX)
    gy, gx = np.gradient(hs, (C.MAP_W / C.M) / height_m.shape[1])
    rule = classify(hexes, land, river_near, lc, np.hypot(gx, gy), elev)
    del hs, gy, gx
    counts = {k: sum(1 for h in hexes.values() if h.kind == k) for k in (DRY, COAST, RIVER, WATER)}
    log(f"hexes: {len(hexes):,} on the map: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    n_cls = {c: sum(1 for h in hexes.values() if h.kind != WATER and h.cls == c) for c in MOUNTAIN}
    log(f"hexes: mountains {n_cls['rock']} rock, {n_cls['mforest']} mountain forest (of the land's "
        f"{len(hexes) - counts[WATER]:,}); their slopes: rock from {rule.get('rock', 0):.1f} degrees, forest from "
        f"{rule.get('steep', 0):.1f}, or from {rule.get('high', 0):.1f} at {MFOREST_HIGH_M:.0f} m real")
    for _name, chain in causeway_chains():
        for k in chain:
            if k in hexes:
                hexes[k].causeway = True
    rw_ = river_water if river_water is not None else np.zeros(land.shape, bool)
    pinched = pinched_ground(land, rw_)
    log(f"links: {int(pinched.sum()):,} samples of dry ground no movement circle would cover "
        f"({pinched.sum() / max(1, land.sum()):.2%} of the land): no road goes over them")
    link_ok = links(hexes, land, rw_, pinched)
    placed, ports = place_towns(hexes, tiles, towns, log, link_ok)
    log(f"towns: {len(placed)} of {len(towns)} laid with D-Day's town tiles "
        f"({sum(len(v) for v in placed.values())} hexes)")
    # each hex's height for the roads' climbing cost: the mean of its land (its centre's one sample sat on a ridge or
    # in a gully by chance: with it, SLOPE_COST 0.15 laid more road hexes over the mountains than 0.08, 2026-11-07)
    height = {}
    for k, h in hexes.items():
        rs, cs, inside = _inside(h, height_m.shape)
        ok = inside & land[rs, cs] if land.shape == height_m.shape else inside
        height[k] = float(height_m[rs, cs][ok].mean()) if ok.any() else float(_raster_at(height_m, h.x, h.y))
    # HQs: a dry, free hex beside each HQ capital's town, on the side nearest the map's middle
    hq_hexes = {}
    for name in hq_towns:
        cells = placed.get(name)
        if not cells:
            continue
        ring = {nb for c in cells for _e, nb in _neighbours(c)} - set(cells)
        free = [k for k in ring if k in hexes and hexes[k].kind == DRY and hexes[k].town is None]
        if not free:
            continue
        cx, cy = C.MAP_W / 2, C.MAP_H / 2
        # (off the mountains where it can: the HQ and its depots want level ground)
        k = min(free, key=lambda k_: (hexes[k_].cls in MOUNTAIN, math.hypot(hexes[k_].x - cx, hexes[k_].y - cy)))
        hexes[k].hq = True
        hq_hexes[name] = k
    # roads: every HQ, and every town exit (port) its own terminal, so the tree reaches each of a town's tiles (a
    # cluster's tiles' streets don't meet inside it: joined by one exit only, 56 towns had street tiles and their
    # dead ends off the network, Paris and Madrid touching it by a 0.2 m stub, review 2026-11-07). Each exit's hex
    # outside the town carries the road in, joined or a dead end, unless route() gives it up (its hex's roads would
    # make a set D-Day has no dry tile for).
    # (the tree grows from the HQ nearest the map's middle, so islands' towns are the ones left out)
    farm_sets, forest_sets = road_sets(tiles)

    def allowed(k, edges) -> bool:
        return frozenset(edges) in (forest_sets if hexes[k].cls in WOODED else farm_sets)

    def _root(n_):
        k_ = placed[n_][0]
        return (0 if n_ in hq_towns else 1, math.hypot(hexes[k_].x - C.MAP_W / 2, hexes[k_].y - C.MAP_H / 2))
    names = sorted(ports, key=_root)
    into: dict = {}                      # the hex outside a town -> {its edge toward the town: the town}
    for name in names:
        for key, e in ports[name]:
            di, dj = T.NEIGHBOUR[e]
            nb = (key[0] + di, key[1] + dj)
            if _passable(hexes.get(nb)) and link_ok(key, e):    # (the way out over dry ground too)
                into.setdefault(nb, {})[(e + 3) % 6] = name
    hq_names = sorted(hq_hexes, key=_root)
    doors = list(into)
    terminals = [[hq_hexes[n_]] for n_ in hq_names] + [[k] for k in doors]
    fixed = {k: set(v) for k, v in into.items()}
    edges, reached = route(hexes, terminals, height, link_ok, allowed, fixed)
    lost_hq = [n_ for g, n_ in enumerate(hq_names) if g not in reached]
    if lost_hq:
        raise ValueError(f"no road reaches the HQ beside {', '.join(lost_hq)}")
    on_tree = {doors[g - len(hq_names)] for g in reached if g >= len(hq_names)}
    joined = {into[k][e] for k in on_tree for e in fixed[k]}
    dropped = [n_ for n_ in names if n_ not in joined]
    for name in dropped:                 # on an island no causeway joins (or walled in): no town there
        for key in placed.pop(name):
            hexes[key].tile, hexes[key].town = None, None
        ports.pop(name)
    if dropped:
        log(f"towns: {', '.join(dropped)} left out: no road can reach them (islands, or walled in by the coast)")
    gone = set(dropped)
    for k in into:
        fixed[k] = {e for e in fixed[k] if into[k][e] not in gone}
    n_joined = sum(len(fixed[k]) for k in on_tree)
    stubs = sum(len(v) for k, v in fixed.items() if k not in on_tree)
    shut = sum(1 for k, v in into.items() for e, n_ in v.items() if n_ not in gone and e not in fixed[k])
    for k, es in fixed.items():
        hexes[k].road |= es
    for a, b in edges:
        for e, nb in _neighbours(a):
            if nb == b:
                hexes[a].road.add(e)
                hexes[b].road.add((e + 3) % 6)
    # road tiles
    by_set = T.road_tiles(tiles)
    by_set_forest = T.road_tiles(tiles, forest=True)
    roads_laid = unfit = 0
    for k, hx in hexes.items():
        if not hx.road or hx.town is not None:
            continue
        if not allowed(k, hx.road):      # (never, but for a path that loops back through a hex)
            unfit += 1
        w = frozenset(hx.road)
        opts = (by_set_forest.get(w) if hx.cls in WOODED else None) or by_set.get(w)
        if not opts:
            continue
        opts = [opts[(_h(k) + n_) % len(opts)] for n_ in range(len(opts))]
        if hx.kind != DRY:               # (by the water: the tile whose road runs least over the sea or a lake, links()
            #                              only tests the straight way through the hex, review 2026-11-07)
            opts.sort(key=lambda o: _over_sea(tiles[o[0]], o[1], hx, land))
        hx.tile, hx.turn = opts[0]
        roads_laid += 1
    # the rest of the dry land, by class (where ddaytiles names them, only the class's tiles whose picture holds no
    # D-Day river: dry_pool); the mountains none (hexdress dresses them by small blocks, as the coast)
    pool = getattr(T, "dry_pool", None)
    pick = {c: (pool(tiles, ids) if pool is not None else ()) or ids
            for c, ids in (("farm", T.FARM), ("forest", T.FOREST), ("marsh", T.MARSH))}
    for k, hx in hexes.items():
        if hx.tile is None and hx.kind == DRY and hx.cls not in MOUNTAIN:
            ids = pick[hx.cls]
            hx.tile = ids[_h(k, 1) % len(ids)]
            hx.turn = (_h(k, 2) % 6) * 60
    notes = [f"roads: {len(edges)} hex steps in the tree, {roads_laid} road tiles; town exits: {n_joined} joined, "
             f"{stubs} closed by a dead end, {shut} left shut (their hex's roads would make a set D-Day has no dry "
             f"tile for)" + (f"; {unfit} hexes with such a set all the same" if unfit else "")]
    log(notes[-1])
    return Plan(hexes, placed, ports, hq_hexes, notes)


def road_component(plan: Plan, tiles: dict) -> set:
    """The hexes of the biggest piece of road the tiles make together (a tile's road edge joined to its neighbour's
    opposite one): the supply network must be one piece (rusemod.roadnet), so only these go into roads.toml."""
    H = plan.hexes

    def redges(hx):
        t = tiles.get(hx.tile) if hx.tile is not None else None
        return t.world_edges(hx.turn) if t and t.edges else frozenset()
    seen, best = set(), set()
    for k, hx in H.items():
        if k in seen or not redges(hx):
            continue
        comp, st = {k}, [k]
        seen.add(k)
        while st:
            u = st.pop()
            for e in redges(H[u]):
                di, dj = T.NEIGHBOUR[e]
                v = (u[0] + di, u[1] + dj)
                if v in H and v not in seen and (e + 3) % 6 in redges(H[v]):
                    seen.add(v)
                    comp.add(v)
                    st.append(v)
        if len(comp) > len(best):
            best = comp
    return best


def road_lines(plan: Plan, tiles: dict) -> list:
    """The roads as polylines (map units) for roads.toml: every road tile's own road (its asphalt's centre line,
    turned and moved to its hex) and every town tile's, so the supply network follows the asphalt drawn."""
    out = []
    main = road_component(plan, tiles)
    for key, hx in plan.hexes.items():
        if hx.tile is None or key not in main:
            continue
        t = tiles.get(hx.tile)
        if not t or not t.roads:
            continue
        for ln in t.roads:
            pts = [(hx.x + rx, hx.y + ry) for rx, ry in (T.rotate(px, py, hx.turn) for px, py in ln)]
            out.append(np.asarray(pts))
    return out
