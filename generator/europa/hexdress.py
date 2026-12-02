"""v2: the hex plan (hexplan) made into what the mod's files say, the way D-Day itself is dressed (docs/v2-design.md):

  - the ground picture: every land hex a `stamp` of D-Day's own picture of its tile (the place D-Day draws that
    tile best, ddaytiles.Tile.best), a hex seam to seam with its neighbours (shape "hex", edge "none"), turned with
    the tile; coast and river hexes only where the land is (the relief's area 1), and so the hexes along the map's
    borders that lie only partly on it (no tile there: a farm's or a wood's picture by their land cover);
  - the scenery: every tile's block placed again by reference ([[section]] block = <D-Day block>), and D-Day's
    small meadow clumps by reference on the dry ground of coast and river hexes;
  - the mountains (hexplan's classes "mforest" and "rock", no tile but a road's or a town's): a forest tile's
    picture, rock painted over their steep ground and snow over the highest (the relief's areas 3 and 4); D-Day's
    small woods, groups of forest trees and clumps of bushes by reference on the wooded ones, its stones and pebbles
    and a few trees below the tree line on the rocky ones (mountain_spots);
  - the small blocks (clumps, tree groups and rows, small woods) not drawn from far (SMALL_LEVELS), the tiles at
    their own levels;
  - the supply depots: beside straight road tiles, DEPOT_OFF_M off the road, their back to it as D-Day's are, on a
    spot of the tile no tree, hedge, fence or house stands on;
  - the HQs: on their hex, off its road.
The cover (hiding) and the collision of the tiles laid: europa/collision.py.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np

from . import config as C
from . import ddaytiles as T
from . import hexplan as HP

EDGE0 = (math.cos(math.radians(30.0)), math.sin(math.radians(30.0)))   # the way a hex's edge 0 faces
LAND_AREA = 1                      # the relief's area picture: 1 = land (not the sea, a lake or a river)
RIVER_AREA = 2
DEPOT_OFF_M = 46.0                 # D-Day: each depot this far off a straight road (research 2026-11-07)
DEPOT_CLEAR_M = 17.0               # nothing that stands up within this of a depot's middle (its slab ~30 m across)
DEPOT_SPACING_M = 1100.0           # game metres between depots at least (D-Day: 46 on 12 x 8 cells)
HQ_DEPOTS = 2
HQ_DEPOT_M = (260.0, 900.0)
HQ_ROAD_M = (38.0, 75.0, 50.0)     # an HQ this far from its tile's asphalt (least, most, best): game metres
HQ_CLEAR_M = 26.0                  # ... with nothing standing up this near its middle, if the tile has such room
HQ_INSIDE_M = 30.0                 # ... and this far inside its hex
CLUMP_STEP_M = 60.0
CLUMP_SHORE_M = 12.0               # a clump's middle at least this far from the water
BANK_STEP_M = 40.0                 # trees on a river's banks: a spot this far apart along it, each side
BANK_SHARE = 0.6                   # ... of which this many get trees
BANK_OFF_M = 14.0                  # ... this far out from the water's edge
RIVER_STEP_M = 5.0                 # (rivers.STEP_M)
SPOTS_CACHE = C.BUILD / "v2_depot_spots.json"
# The depot spots the released map (v0.1.0) was built with, kept with the project: a build/ without SPOTS_CACHE (a
# fresh clone) starts from them, so it builds the same map, the same depots. They were worked out by an earlier
# version of depot_spots (2026-11-07, before the tiles' road lines were last refined): worked out again from today's
# tiles, 3 of the 8 straight road tiles' spots move and the map gets 45 depots instead of 46. Delete both files to
# work them out again (a different map, and join code, from the release's).
SPOTS_FROZEN = C.DATA / "dday" / "v2_depot_spots.json"
# what stands up: a depot never goes on these (D-Day's names; vegetation by its category or name, the rest by group)
TALL = ("arbre", "pommier", "chene", "hetre", "peuplier", "platane", "saule", "bouleau", "sapin", "pin_", "pins",
        "haie", "tree", "orme", "frene", "noyer", "cypres", "olivier", "palmier", "foret", "bosquet")
TALL_PROPS = ("barriere", "mur", "cloture", "muret", "portail", "grillage", "poteau", "meule", "charrette", "tas")
TREE_CATEGORY = "vegetation/arbres"   # the game editor's class of every tree (D-Day's Charme_01, Chataigner_01 and
                                      # Epicea_01 match no name in TALL: review 2026-11-07)

# --- the mountains (playtest, 2026-11-07: "the mountains look wrongly dressed: fields and villages on steep slopes,
# no rock"; the mountain-look report of the same day) ---
MOUNTAIN = ("mforest", "rock")     # hexplan.classify's mountain classes: steep or high wooded ground, and the ground
                                   # at and above the tree line. Their hexes hold no tile but a road's or a town's
ROCK_AREA = 3                      # the relief's area picture: steep ground of a mountain hex no tile covers, rock
SNOW_AREA = 4                      # ... and its ground SNOW_M real metres high and more, snow
ROCK_SLOPE = {"mforest": 30.0, "rock": 22.0}   # the game ground's slope (degrees, smoothed: ROCK_SMOOTH_PX) painted
                                   # rock. The report's thresholds, kept for the taller relief of 2026-11-07 (relief
                                   # p23: the mountains' slopes p50 15.4, p90 33.9, p99 45.1 deg, Italie's 16, 35.5,
                                   # 54): on it 30 deg is the mountain forest's ~p80, 20% of its ground painted rock,
                                   # 455 ha (the report's 485 ha on the old relief); 22 deg 54% of the rocky hexes'
                                   # (139 ha; 136): above the tree line any ground steeper than a meadow lies bare.
                                   # Italie's own ground is greyest at 25 deg and more
ROCK_SMOOTH_PX = 1.0               # relief samples (4.9 m) the slope is smoothed by first
ROCK_MIN_PX = 6                    # ... and a piece of rock of fewer samples left land (~145 m2: 27% of the pieces were
                                   # of one sample, 2026-11-07)
SNOW_M = 2800.0                    # real metres (the summer snow line of the Alps; 62 ha of the map)
ROCK_TEXTURE = "swatch:dday:rock"  # D-Day's own rock ground, whole (the game's france/stickers02/roche_03_d is a
                                   # sticker: 73% of it see-through, its outline again every 31.5 m: 2026-11-07)
SNOW_TEXTURE = "game:ardennes/stickers/plaque_neige"   # the game's snow patch (half of it see-through: the rock and
                                   # the forest floor under it show through in patches, as on a summer peak)
AREA_MIN_PX = 4                    # a hex gets a rock or a snow stroke for this many samples of the area at least
MTN_STEP_M = 34.0                  # a mountain hex's spots this far apart (~38 a hex)
MTN_PATCHES = (245, 133, 131)      # D-Day's own small woods, 1,105-1,180 objects, 88-114 trees each (245: the most
                                   # spruce, 13 Epicea_01), placed where one fits whole: dry, gentle, its own hex or a
                                   # free one round it
MTN_TREES = (541, 799, 934)        # D-Day's groups of forest trees and nothing else: 35, 23 and 17 trees of elm,
MTN_TREE_P = (0.5, 0.3, 0.2)       # hornbeam, beech, oak, birch in 35, 23 and 36 objects. (ddaytiles.TREE_GROUPS
                                   # are no wood: 816 is an orchard of 30 apple trees with barrels, crates and fences,
                                   # 916 beeches round a water tower, a hay cart and a wrecked lorry)
MTN_UNDER = 416                    # D-Day's clump of bushes, grass and 21 trees (it lays it on slopes up to 44 deg)
ROCK_CLUMPS = (415, 990, 855, 856, 857)   # D-Day's stones and pebbles in grass, and pebbles alone
ROCK_CLUMP_P = (0.25, 0.3, 0.1, 0.15, 0.2)
PATCH_MOST = 1                     # small woods a mountain hex gets at most (each ~10 objects for a tree: the object
                                   # budget is the tree groups')
PATCH_SLOPE = 20.0                 # degrees: a small wood where its ground is this steep at most (D-Day lays 245, 133
                                   # and 131 on 3-4 deg, 11 at most: their undergrowth and ground decals lie flat)
TREE_SLOPE = 35.0                  # ... a group of trees up to this (Italie's woods stand on 25 deg and more)
UNDER_SHARE = 0.06                 # a wooded spot's share of bushes (MTN_UNDER) instead of trees
STEEP_SHARE = 0.4                  # a spot steeper than TREE_SLOPE: this share gets bushes, or stones on rock
STONE_SHARE = 0.4                  # a rocky hex's spots with stones
KRUMMHOLZ_SHARE = 0.35             # ... its spots below the tree line with a group of trees
TREE_LINE_M = (2000.0, 60.0, 46.0)   # real metres at 46 N, this many less a degree north (hexplan's rock class;
                                     # hexplan.tree_line_m where it has it)
SMALL_LEVELS = 0x17                # the small blocks' levels: all but far (0x08). The far list held 3.05 M objects
                                   # against D-Day's 0.86 M, 0.81 M of them the small blocks (lag report 2026-11-07)
SHAPES_CACHE = C.BUILD / "v2_block_shapes.json"


def _tall(name: str, group: str, category: str = "") -> bool:
    n = name.rsplit("/", 1)[-1].lower()
    if group == "building":
        return True
    if group == "vegetation":
        return (category or "").lower().startswith(TREE_CATEGORY) or any(k in n for k in TALL)
    if group == "prop":
        return any(k in n for k in TALL_PROPS)
    return False


# --- the ground picture -----------------------------------------------------------------------------------------------
RIM_STEP_M = 12.0                  # the border's part hexes: sampled this far apart for land and its cover


def _stamp(tiles: dict, k: tuple, x: float, y: float, tid, turn: int, cls: str, within: str):
    """One hex's stamp of its tile's D-Day picture; a hex no tile covers lent the picture of a tile of its class
    (a FOREST tile for a wood or a mountain, else a FARM one), picked and turned by its key. None when the tile has
    no picture."""
    from rusemod.brush import Stroke
    if tid is None:
        ids = T.FOREST if cls == "forest" or cls in MOUNTAIN else T.FARM
        tid = ids[HP._h(k, 3) % len(ids)]
        turn = (HP._h(k, 4) % 6) * 60
    t = tiles[tid]
    if t.best is None:
        return None
    bx, by, bt = t.best
    # a stamp reads at its middle + (sx, sy) + each point's offset turned back by `turn` (brush.source_of): the tile
    # laid turned `turn` here, drawn turned `bt` at D-Day's place, reads turned by bt - turn
    return Stroke("stamp", float(x), float(y), T.HEX_R, shape="hex", dx=EDGE0[0], dy=EDGE0[1], edge="none",
                  sx=float(bx - x), sy=float(by - y), turn=float((turn - bt) % 360.0), clear=False, within=within)


def rim_sites(plan: HP.Plan) -> list:
    """The lattice's sites along the map's borders whose hex lies partly on the map: [((i, j), x, y)]. hexplan.lattice
    keeps only the hexes wholly on it (so no tile or road reaches past the edge), which left a band up to a hex wide
    along every border unstamped, the flat coat colour (3.7 game km2 of land: review 2026-11-07)."""
    out = []
    jmax = int(C.MAP_W / T.BJ[0]) + 3
    for j in range(-2, jmax):
        x = T.ORIGIN[0] + j * T.BJ[0]
        if x + T.HEX_RC <= 0 or x - T.HEX_RC >= C.MAP_W:
            continue
        i0 = int((0 - T.ORIGIN[1] - j * T.BJ[1]) / T.BI[1]) - 3
        i1 = int((C.MAP_H - T.ORIGIN[1] - j * T.BJ[1]) / T.BI[1]) + 3
        for i in range(i0, i1 + 1):
            if (i, j) in plan.hexes:
                continue
            sx, sy = T.site(i, j)
            if sy + T.HEX_R <= 0 or sy - T.HEX_R >= C.MAP_H:
                continue
            out.append(((i, j), sx, sy))
    return out


def _rim_class(x: float, y: float, land: np.ndarray, lc: np.ndarray) -> str | None:
    """A border part hex's land class from its points on the map (RIM_STEP_M apart): None when none is land, else
    "forest" where trees cover at least half its land (hexplan.classify's rule), else "farm"."""
    from . import landcover as L
    step = RIM_STEP_M * C.M
    g = np.arange(-T.HEX_RC, T.HEX_RC + step, step)
    gx, gy = np.meshgrid(x + g, y + g)
    px, py = gx.ravel(), gy.ravel()
    ox, oy = px - x, py - y
    inside = np.max(np.stack([ox * math.cos(math.radians(30 + 60 * e)) + oy * math.sin(math.radians(30 + 60 * e))
                              for e in range(6)]), axis=0) <= T.HEX_R
    inside &= (px >= 0) & (px < C.MAP_W) & (py >= 0) & (py < C.MAP_H)
    px, py = px[inside], py[inside]
    if not len(px):
        return None
    dry = HP._raster_at(land, px, py)
    if not dry.any():
        return None
    cl = HP._raster_at(lc, px[dry], py[dry])
    return "forest" if np.isin(cl, (L.TREE, L.MANGROVE)).mean() >= 0.5 else "farm"


def stamps(plan: HP.Plan, tiles: dict, land: np.ndarray | None = None, lc: np.ndarray | None = None,
           log=None) -> list:
    """Every land hex's stamp: a dry hex's whole, a coast or river hex's on its land only (the relief's area 1);
    with `land` and `lc` (the land and its land cover, north row first over the map) also the border's part hexes
    (rim_sites) that hold land, on their land only (the stamp itself stops at the map's edge)."""
    out = []
    for k, hx in sorted(plan.hexes.items()):
        if hx.kind == HP.WATER:
            continue
        s = _stamp(tiles, k, hx.x, hx.y, hx.tile, hx.turn, hx.cls,
                   "" if hx.kind == HP.DRY else f"europa:{LAND_AREA}")
        if s is not None:
            out.append(s)
    if land is not None and lc is not None:
        n_rim = 0
        for k, x, y in rim_sites(plan):
            cls = _rim_class(x, y, land, lc)
            if cls is None:
                continue
            s = _stamp(tiles, k, x, y, None, 0, cls, f"europa:{LAND_AREA}")
            if s is not None:
                out.append(s)
                n_rim += 1
        if log is not None:
            log(f"stamps: {n_rim} of the border's part hexes hold land, stamped on it")
    return out


def _mountain_free(hx) -> bool:
    """A mountain hex no tile covers (hexplan leaves a road's or a town's tile on its mountains): dressed here."""
    return hx.cls in MOUNTAIN and hx.tile is None and hx.kind != HP.WATER


def area_picture(land: np.ndarray, river_water: np.ndarray, plan: HP.Plan | None = None,
                 slope: np.ndarray | None = None, elev: np.ndarray | None = None) -> np.ndarray:
    """The relief's area picture (north row first): 1 on land, 2 in a river, 0 in the sea and the lakes; with the
    plan and the ground's `slope` (degrees on the relief's grid) also 3 (ROCK_AREA) on a free mountain hex's
    (_mountain_free) land at its class's ROCK_SLOPE and steeper, and with the real elevation (`elev`, metres on the
    relief's grid) 4 (SNOW_AREA) where that is SNOW_M and more. A tile's hex keeps 1: its own picture is D-Day's.
    (A coast or river hex's stamp lays on area 1 only: its rock and snow are the texture strokes', mountain_strokes.)"""
    a = np.zeros(land.shape, np.uint16)
    a[land] = LAND_AREA
    a[land & river_water] = RIVER_AREA
    if plan is None or slope is None:
        return a
    from scipy import ndimage
    s = ndimage.gaussian_filter(np.asarray(slope, np.float32), ROCK_SMOOTH_PX)
    for _k, hx in sorted(plan.hexes.items()):
        if not _mountain_free(hx):
            continue
        rs, cs, inside = HP._inside(hx, land.shape)
        win = a[rs, cs]                                   # (a view: written through)
        ok = inside & (win == LAND_AREA)
        win[ok & (s[rs, cs] >= ROCK_SLOPE[hx.cls])] = ROCK_AREA
        if elev is not None:
            win[ok & (elev[rs, cs] >= SNOW_M)] = SNOW_AREA
    lab, n = ndimage.label(a == ROCK_AREA)        # no rock in specks: a piece of fewer than ROCK_MIN_PX is land
    if n:
        speck = np.bincount(lab.ravel()) < ROCK_MIN_PX
        speck[0] = False
        a[speck[lab]] = LAND_AREA
    return a


def mountain_strokes(plan: HP.Plan, areas: np.ndarray, relief: str = "europa") -> list:
    """The rock and the snow of every free mountain hex: a `texture` stroke over its hex within the relief's area 3
    (ROCK_TEXTURE) and one within area 4 (SNOW_TEXTURE), where it holds AREA_MIN_PX samples of it. Each reaches
    0.75 of an area sample past its hex, so the samples its edge cuts are painted whole (a coast hex's stamp leaves
    them); `rocks` and `decals` off: no 3D rock (655 a ha, past the scenery's room) nor decals, untried in the game;
    `clear` off: the plants of the blocks over it stay."""
    from rusemod.brush import Stroke
    rows, cols = areas.shape
    reach = T.HEX_R + 0.75 * C.MAP_W / cols
    out = []
    for _k, hx in sorted(plan.hexes.items()):
        if not _mountain_free(hx):
            continue
        rs, cs, inside = HP._inside(hx, areas.shape)
        win = areas[rs, cs][inside]
        for area, tex in ((ROCK_AREA, ROCK_TEXTURE), (SNOW_AREA, SNOW_TEXTURE)):
            if int(np.count_nonzero(win == area)) >= AREA_MIN_PX:
                out.append(Stroke("texture", float(hx.x), float(hx.y), reach, shape="hex", dx=EDGE0[0], dy=EDGE0[1],
                                  edge="none", texture=tex, rocks=False, decals=False, clear=False,
                                  within=f"{relief}:{area}"))
    return out


# --- the scenery ------------------------------------------------------------------------------------------------------
def _at(mask: np.ndarray, x: float, y: float) -> bool:
    rows, cols = mask.shape
    return bool(mask[min(rows - 1, max(0, int(y / C.MAP_H * rows))), min(cols - 1, max(0, int(x / C.MAP_W * cols)))])


def block_shapes(ids) -> dict:
    """{block: (x, y, r, n)}: where each of these D-Day blocks' objects lie about its origin (the middle of their box
    and half its longer side, game metres: 245's lie 90 m west and 56 m north of it) and how many it holds. Cached
    in SHAPES_CACHE."""
    have = {}
    if SHAPES_CACHE.exists():
        have = {int(k): tuple(v) for k, v in json.loads(SHAPES_CACHE.read_text(encoding="utf-8")).items()}
    missing = sorted({int(b) for b in ids} - set(have))
    if missing:
        from rusemod.scenery import IDENTITY
        from . import dday
        sc, _descs = dday._read_game()
        for b in missing:
            p = np.asarray([(m[3], m[7]) for _s, m in sc.walk(b, IDENTITY)], float).reshape(-1, 2) / C.M
            lo, hi = (p.min(axis=0), p.max(axis=0)) if len(p) else (np.zeros(2), np.zeros(2))
            have[b] = (round(float(lo[0] + hi[0]) / 2, 1), round(float(lo[1] + hi[1]) / 2, 1),
                       round(float(max(hi - lo)) / 2, 1), len(p))
        SHAPES_CACHE.write_text(json.dumps({str(k): v for k, v in sorted(have.items())}), encoding="utf-8")
    return {int(b): have[int(b)] for b in ids}


def _spills(plan: HP.Plan, k: tuple, hx, x: float, y: float, r: float) -> bool:
    """Whether a block reaching `r` (map units) round (x, y) in hex `k` crosses one of its edges into a hex a tile
    covers (a road's trees on its asphalt, a wood in a town); into a free hex (coast, river, mountain) it may."""
    for e in range(6):
        a = math.radians(30 + 60 * e)
        if (x - hx.x) * math.cos(a) + (y - hx.y) * math.sin(a) + r > T.HEX_R:
            di, dj = T.NEIGHBOUR[e]
            nb = plan.hexes.get((k[0] + di, k[1] + dj))
            if nb is not None and nb.tile is not None:
                return True
    return False


def _choose(ids: tuple, shares: tuple, u: float) -> int:
    """The one of `ids` a draw `u` (0..1) falls on, each taking its share of the way."""
    edge = np.cumsum(shares) / sum(shares)
    return int(ids[min(len(ids) - 1, int(np.searchsorted(edge, u, side="right")))])


def _tree_line_m(x: float, y: float) -> float:
    """The tree line at a map point (real metres) by its latitude: hexplan's (tree_line_m, its rock class's) where it
    has one, else TREE_LINE_M."""
    from . import project as P
    _lon, lat = P.map_to_lonlat(x, y)
    own = getattr(HP, "tree_line_m", None)
    if own is not None:
        return float(own(float(lat)))
    top, per, at = TREE_LINE_M
    return float(top - per * (float(lat) - at))


def mountain_spots(plan: HP.Plan, dry: dict, slope: np.ndarray | None = None, elev: np.ndarray | None = None,
                   areas: np.ndarray | None = None) -> list:
    """D-Day's own small blocks on every free mountain hex (_mountain_free), by reference: (block, x, y, turn), each
    block's objects centred on its spot (block_shapes). `dry` as clump_spots'; `slope` (degrees), `elev` (real metres)
    and `areas` (area_picture's) on the relief's grid, north row first (missing: flat, no tree line, no rock or snow).
      - a wooded hex ("mforest"): a small wood (MTN_PATCHES) where one fits whole (dry 42 m, PATCH_SLOPE at most,
        none of it spilling into a tile's hex); on a MTN_STEP_M grid round it groups of trees (MTN_TREES) up to
        TREE_SLOPE, now and then bushes (MTN_UNDER); steeper, bushes on STEEP_SHARE of the spots, stones where it
        is rock;
      - a rocky hex ("rock"): stones and pebbles (ROCK_CLUMPS) on STONE_SHARE of the spots, a group of trees on some
        below the tree line;
      - nothing on snow, and nothing a tile's hex would get a share of."""
    shapes = block_shapes(MTN_PATCHES + MTN_TREES + (MTN_UNDER,) + ROCK_CLUMPS)
    step = MTN_STEP_M * C.M
    n = int(T.HEX_RC // step) + 1
    out = []

    def at(a, x, y, default=0.0):
        return float(HP._raster_at(a, x, y)) if a is not None else default

    def ground_slope(x, y, r):
        """The mean slope of a block's ground: its middle and 8 points round it at 0.6 of its reach."""
        if slope is None:
            return 0.0
        g = np.array([0.0] + [0.6 * r] * 8)
        t = np.radians(np.arange(9) * 45.0)
        return float(np.mean(HP._raster_at(slope, x + g * np.cos(t), y + g * np.sin(t))))

    def lay(b, x, y, turn):
        cx, cy, _r, _n = shapes[b]
        ox, oy = T.rotate(cx * C.M, cy * C.M, turn)
        out.append((int(b), float(x - ox), float(y - oy), float(turn)))

    def fits(k, hx, b, x, y):
        return not _spills(plan, k, hx, x, y, 0.85 * shapes[b][2] * C.M)

    for k in sorted(k for k, hx in plan.hexes.items() if _mountain_free(hx)):
        hx = plan.hexes[k]
        rng = np.random.default_rng(HP._h(k, 7))
        woods = []                                    # (x, y, reach) of the small woods laid
        if hx.cls == "mforest":
            tries = [(0.0, 0.0)] + [(0.45 * T.HEX_R * math.cos(math.radians(30 + 60 * e)),
                                     0.45 * T.HEX_R * math.sin(math.radians(30 + 60 * e)))
                                    for e in rng.permutation(6)]
            for dx, dy in tries:
                if len(woods) >= PATCH_MOST:
                    break
                b = int(MTN_PATCHES[int(rng.integers(len(MTN_PATCHES)))])
                x, y, r = hx.x + dx, hx.y + dy, shapes[b][2] * C.M
                if (_at(dry[42], x, y) and at(areas, x, y, LAND_AREA) == LAND_AREA
                        and ground_slope(x, y, r) <= PATCH_SLOPE and fits(k, hx, b, x, y)):
                    lay(b, x, y, float(rng.uniform(0, 360)))
                    woods.append((x, y, 0.9 * r))
        below = elev is not None and hx.cls == "rock"
        line = _tree_line_m(hx.x, hx.y) if below else 0.0
        for a in range(-n, n + 1):
            for c in range(-n, n + 1):
                x = hx.x + (a + rng.uniform(-0.35, 0.35)) * step
                y = hx.y + (c + 0.5 * (a % 2) + rng.uniform(-0.35, 0.35)) * step
                turn = float(rng.uniform(0, 360))
                pick, kind = rng.random(), rng.random()
                if T.site_of(x, y) != k or any(math.hypot(x - wx, y - wy) < wr for wx, wy, wr in woods):
                    continue
                area = at(areas, x, y, LAND_AREA)
                if area == SNOW_AREA or not _at(dry[12], x, y):
                    continue
                trees, stones = _choose(MTN_TREES, MTN_TREE_P, kind), _choose(ROCK_CLUMPS, ROCK_CLUMP_P, kind)
                steep = ground_slope(x, y, shapes[trees][2] * C.M) > TREE_SLOPE
                if hx.cls == "mforest":
                    if steep:
                        b = (stones if area == ROCK_AREA else MTN_UNDER) if pick < STEEP_SHARE else None
                    elif pick < UNDER_SHARE:
                        b = MTN_UNDER
                    else:
                        b = trees if _at(dry[20], x, y) else MTN_UNDER
                else:
                    if (below and not steep and pick < KRUMMHOLZ_SHARE and at(elev, x, y) < line
                            and _at(dry[20], x, y)):
                        b = trees
                    elif rng.random() < STONE_SHARE:
                        b = stones
                    else:
                        b = None
                if b is not None and fits(k, hx, b, x, y):
                    lay(b, x, y, turn)
    return out


def clump_spots(plan: HP.Plan, dry: dict, rivers: list, slope: np.ndarray | None = None,
                elev: np.ndarray | None = None, areas: np.ndarray | None = None) -> list:
    """D-Day's own small blocks on the dry ground of coast and river hexes no tile covers: (block, x, y, turn).
    `dry`: {metres: land at least that far from any water} (north row first over the map), for 12, 20 and 42 m.
      - a wood's hex: D-Day's wood patches where one fits, groups of trees where not;
      - any other: meadow clumps, now and then a group or a row of trees;
      - along every river: trees on both banks, the rows along the river;
      - a mountain hex (dry, coast or river) no tile covers: mountain_spots (with `slope`, `elev` and `areas`)."""
    step = CLUMP_STEP_M * C.M
    out = mountain_spots(plan, dry, slope, elev, areas)
    n = int(T.HEX_RC // step) + 1
    free = {k for k, hx in plan.hexes.items() if hx.kind in (HP.COAST, HP.RIVER) and hx.tile is None
            and hx.cls not in MOUNTAIN}
    for k in sorted(free):
        hx = plan.hexes[k]
        rng = np.random.default_rng(HP._h(k, 5))
        for a in range(-n, n + 1):
            for b in range(-n, n + 1):
                x = hx.x + (a + rng.uniform(-0.35, 0.35)) * step
                y = hx.y + (b + 0.5 * (a % 2) + rng.uniform(-0.35, 0.35)) * step
                turn = float(rng.uniform(0, 360))
                pick = rng.random()
                if T.site_of(x, y) != k:
                    continue
                if hx.cls == "forest":
                    if _at(dry[42], x, y):
                        out.append((int(T.WOOD_PATCHES[int(rng.integers(len(T.WOOD_PATCHES)))]), x, y, turn))
                    elif _at(dry[20], x, y):
                        out.append((int(T.TREE_GROUPS[int(rng.integers(len(T.TREE_GROUPS)))]), x, y, turn))
                    continue
                if not _at(dry[12], x, y):
                    continue
                if pick < 0.12 and _at(dry[20], x, y):
                    out.append((int(T.TREE_GROUPS[int(rng.integers(len(T.TREE_GROUPS)))]), x, y, turn))
                elif pick < 0.2 and _at(dry[20], x, y):
                    out.append((int(T.TREE_ROWS[int(rng.integers(len(T.TREE_ROWS)))]), x, y, turn))
                else:
                    ids = T.CLUMPS["meadow"]
                    out.append((int(ids[int(rng.integers(len(ids)))]), x, y, turn))
    # the banks: a row or a group of trees every BANK_STEP_M a side, most of the way along
    every = max(1, int(round(BANK_STEP_M / RIVER_STEP_M)))
    for rv in rivers:
        rng = np.random.default_rng(HP._h(rv.name, len(rv.pts)))
        p = rv.pts
        for i in range(every // 2, len(p) - 1, every):
            d = p[min(len(p) - 1, i + 1)] - p[max(0, i - 1)]
            d = d / max(np.hypot(*d), 1e-9)
            nrm = np.array([-d[1], d[0]])
            along = math.degrees(math.atan2(d[1], d[0]))
            for side in (1, -1):
                if rng.random() > BANK_SHARE:
                    continue
                q = p[i] + side * nrm * (rv.width_m / 2 + BANK_OFF_M) * C.M
                x, y = float(q[0]), float(q[1])
                if T.site_of(x, y) not in free or not _at(dry[12], x, y):
                    continue
                if rng.random() < 0.5:
                    out.append((int(T.TREE_ROWS[int(rng.integers(len(T.TREE_ROWS)))]), x, y, along))
                else:
                    out.append((int(T.TREE_GROUPS[int(rng.integers(len(T.TREE_GROUPS)))]), x, y,
                                float(rng.uniform(0, 360))))
    return out


def small_levels() -> dict:
    """The keywords a small block's [[section]] is made with: levels SMALL_LEVELS (not drawn from far) where the
    engine's SectionArea has `levels`, else none (every level, as before)."""
    from rusemod.scenery import SectionArea
    return {"levels": SMALL_LEVELS} if "levels" in getattr(SectionArea, "__dataclass_fields__", {}) else {}


def sections(plan: HP.Plan, clumps: list) -> list:
    """[[section]]s by reference: one a D-Day block, placed on every hex (or clump spot) that has it. A tile's at
    its own levels (the block's), the small blocks' (`clumps`) at small_levels(); a block that is both (none is)
    gets one of each, the small one named "...s"."""
    from rusemod.scenery import SectionArea
    tiles, small = defaultdict(list), defaultdict(list)
    for _k, hx in sorted(plan.hexes.items()):
        if hx.tile is not None:
            tiles[hx.tile].append((float(hx.x), float(hx.y), float(hx.turn % 360)))
    for b, x, y, turn in clumps:
        small[b].append((x, y, turn))
    lv = small_levels()
    out = [(int(b), SectionArea(f"dday{b}", 0.0, 0.0, 0.0, tuple(p), block=int(b))) for b, p in tiles.items()]
    out += [(int(b), SectionArea(f"dday{b}s" if b in tiles else f"dday{b}", 0.0, 0.0, 0.0, tuple(p), block=int(b),
                                 **lv)) for b, p in small.items()]
    return [s for _b, s in sorted(out, key=lambda bs: (bs[0], bs[1].name))]


def objects_placed(sections_: list) -> dict:
    """{block: objects its places put on the map} of the [[section]]s placed by reference (block_shapes' counts)."""
    shapes = block_shapes([s.block for s in sections_ if s.block is not None])
    out = defaultdict(int)
    for s in sections_:
        if s.block is not None:
            out[int(s.block)] += len(s.places) * int(shapes[int(s.block)][3])
    return dict(out)


# --- depots and HQs ---------------------------------------------------------------------------------------------------
def _straight(t) -> bool:
    return (len(t.edges) == 2 and (t.edges[0] + 3) % 6 == t.edges[1] and not t.is_town and bool(t.roads)
            and t.best is not None)


def depot_spots(tiles: dict, log=print) -> dict:
    """{tile: [(local x, y, side), ...]}: the spots DEPOT_OFF_M off each straight road tile's road (its middle, either
    side) where nothing of the tile stands up within DEPOT_CLEAR_M. Cached in SPOTS_CACHE; without it, the release's
    own (SPOTS_FROZEN)."""
    for kept in (SPOTS_CACHE, SPOTS_FROZEN):
        if kept.exists():
            raw = json.loads(kept.read_text(encoding="utf-8"))
            return {int(k): [tuple(s) for s in v] for k, v in raw.items()}
    from rusemod.scenery import IDENTITY
    from . import dday
    sc, descs = dday._read_game()
    out = {}
    for t in tiles.values():
        if not _straight(t):
            continue
        tall = []
        for s, m in sc.walk(t.id, IDENTITY):
            nm = sc.names[s]
            d = descs.get(nm)
            if d is not None and _tall(nm, d.group, d.category):
                tall.append((m[3], m[7]))
        tall = np.asarray(tall, float).reshape(-1, 2)
        ln = np.asarray(t.roads[0], float)
        # along the road every few metres, out from it DEPOT_OFF_M and on (D-Day's roads run between field fences:
        # the nearest clear spot inside the field beyond), inside the hex by the slab's half size
        seg = np.hypot(*np.diff(ln, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        best = {}
        for s_ in np.arange(0.25, 0.76, 0.05) * cum[-1]:
            i = min(int(np.searchsorted(cum, s_, side="right")) - 1, len(seg) - 1)
            f = (s_ - cum[i]) / max(seg[i], 1e-9)
            at = ln[i] + f * (ln[i + 1] - ln[i])
            d = (ln[i + 1] - ln[i]) / max(seg[i], 1e-9)
            nrm = np.array([-d[1], d[0]])
            for side in (1, -1):
                for off in np.arange(DEPOT_OFF_M, DEPOT_OFF_M + 40.0, 4.0):
                    p = at + side * nrm * off * C.M
                    if max(p[0] * math.cos(math.radians(30 + 60 * e)) + p[1] * math.sin(math.radians(30 + 60 * e))
                           for e in range(6)) > T.HEX_R - DEPOT_CLEAR_M * C.M:
                        break
                    if len(tall) and np.min(np.hypot(*(tall - p).T)) < DEPOT_CLEAR_M * C.M:
                        continue
                    if side not in best or off < best[side][0]:
                        best[side] = (off, (float(p[0]), float(p[1]), float(side * nrm[0]), float(side * nrm[1])))
                    break
        spots = [v[1] for _s, v in sorted(best.items())]
        out[t.id] = spots
    SPOTS_CACHE.write_text(json.dumps({str(k): v for k, v in out.items()}), encoding="utf-8")
    log(f"depot spots: {sum(len(v) for v in out.values())} clear spots on {sum(1 for v in out.values() if v)} "
        f"of {len(out)} straight road tiles")
    return out


def depots(plan: HP.Plan, tiles: dict, main: set, ok_at, hq_xy: list, log=print) -> list:
    """[(x, y, rotation radians)] of the supply depots: near every HQ first, then evenly along the roads."""
    spots = depot_spots(tiles, log)
    cands = []
    for k in sorted(main):
        hx = plan.hexes[k]
        if hx.town is not None or hx.hq or hx.kind != HP.DRY or hx.tile not in spots:
            continue
        for lx, ly, nx, ny in spots[hx.tile]:
            rx, ry = T.rotate(lx, ly, hx.turn)
            wx, wy = T.rotate(nx, ny, hx.turn)          # from the road toward the depot
            x, y = hx.x + rx, hx.y + ry
            if ok_at(x, y):
                # its local -y side faces the road: (sin r, -cos r) = -(wx, wy)
                cands.append((x, y, math.atan2(-wx, wy)))
                break
    if not cands:
        return []
    xy = np.array([(c[0], c[1]) for c in cands])
    chosen: list = []

    def free(i, spacing):
        return not chosen or np.min(np.hypot(*(np.asarray([(c[0], c[1]) for c in chosen]) - xy[i]).T)) >= spacing
    for hx_, hy_ in hq_xy:
        d = np.hypot(xy[:, 0] - hx_, xy[:, 1] - hy_)
        n = 0
        for i in np.argsort(d):
            if d[i] > HQ_DEPOT_M[1] * C.M:
                break
            if d[i] >= HQ_DEPOT_M[0] * C.M and free(i, 250.0 * C.M):
                chosen.append(cands[i])
                n += 1
                if n == HQ_DEPOTS:
                    break
    near_hq = len(chosen)
    rng = np.random.default_rng(1957)
    for i in rng.permutation(len(cands)):
        if free(i, DEPOT_SPACING_M * C.M):
            chosen.append(cands[i])
    log(f"depots: {len(chosen)} ({near_hq} by the HQs) of {len(cands)} road-side spots, "
        f"{DEPOT_SPACING_M:.0f} m apart at least")
    return chosen


TALL_CACHE = C.BUILD / "v2_tile_tall.json"
_TALL: dict = {}


def tile_tall(tids) -> dict:
    """{tile: (n, 2) array}: where each of these D-Day tiles has something standing up (trees, hedges, fences, walls,
    houses), about its middle (map units). Cached in TALL_CACHE."""
    if not _TALL and TALL_CACHE.exists():
        _TALL.update({int(k): np.asarray(v, float).reshape(-1, 2)
                      for k, v in json.loads(TALL_CACHE.read_text(encoding="utf-8")).items()})
    missing = [t for t in set(tids) if t not in _TALL]
    if missing:
        from rusemod.scenery import IDENTITY
        from . import dday
        sc, descs = dday._read_game()
        for tid in missing:
            pts = []
            for s_, m in sc.walk(tid, IDENTITY):
                nm = sc.names[s_]
                d = descs.get(nm)
                if d is not None and _tall(nm, d.group, d.category):
                    pts.append((m[3], m[7]))
            _TALL[tid] = np.asarray(pts, float).reshape(-1, 2)
        TALL_CACHE.write_text(json.dumps({str(k): v.round(1).tolist() for k, v in _TALL.items()}), encoding="utf-8")
    return {t: _TALL[t] for t in tids}


def _to_lines(p: np.ndarray, lines: list) -> np.ndarray:
    """Each point's distance to the nearest of the polylines (map units)."""
    best = np.full(len(p), np.inf)
    for ln in lines:
        ln = np.asarray(ln, float)
        for a, b in zip(ln[:-1], ln[1:]):
            ab = b - a
            t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
            q = a + t[:, None] * ab
            best = np.minimum(best, np.hypot(*(p - q).T))
    return best


def hq_spot(hx, tiles: dict, ok_at=None) -> tuple[float, float]:
    """An HQ's place on its hex: HQ_ROAD_M from the tile's own asphalt (as D-Day's starting points stand beside a
    road), on the spot of the tile with the most room round it (nothing standing up within HQ_CLEAR_M if it can),
    inside the hex by HQ_INSIDE_M, on dry land (`ok_at`)."""
    t = tiles.get(hx.tile) if hx.tile is not None else None
    if t is None or not t.roads:
        return hx.x, hx.y
    tall = tile_tall([t.id])[t.id]
    step = 6.0 * C.M
    g = np.arange(-T.HEX_R, T.HEX_R + step, step)
    gx, gy = np.meshgrid(g, g)
    p = np.stack([gx.ravel(), gy.ravel()], axis=1)
    inside = np.max(np.stack([p[:, 0] * math.cos(math.radians(30 + 60 * e)) + p[:, 1] * math.sin(math.radians(30 + 60 * e))
                              for e in range(6)]), axis=0) <= T.HEX_R - HQ_INSIDE_M * C.M
    p = p[inside]
    road = _to_lines(p, t.roads) / C.M
    room = (np.min(np.hypot(p[:, None, 0] - tall[None, :, 0], p[:, None, 1] - tall[None, :, 1]), axis=1) / C.M
            if len(tall) else np.full(len(p), 99.0))
    best, best_key = None, None
    for (lx, ly), d, r in zip(p, road, room):
        if not HQ_ROAD_M[0] <= d <= HQ_ROAD_M[1]:
            continue
        wx, wy = T.rotate(lx, ly, hx.turn)
        x, y = hx.x + wx, hx.y + wy
        if ok_at is not None and not ok_at(x, y):
            continue
        key = (min(r, HQ_CLEAR_M), -abs(d - HQ_ROAD_M[2]))
        if best_key is None or key > best_key:
            best, best_key = (x, y), key
    return best if best is not None else (hx.x, hx.y)


# --- bridges ----------------------------------------------------------------------------------------------------------
def crossings(road_lines: list, rivers: list, near_m: float = 6.0) -> list:
    """Points of the roads over a river (where the build puts its bridges), every 2 m along them. (The river blocks
    no longer leave them open: the build opens each bridge's deck after the blocks; review 2026-11-07.)"""
    from scipy.spatial import cKDTree
    if not rivers or not road_lines:
        return []
    pts = np.concatenate([rv.pts for rv in rivers])
    half = np.concatenate([np.full(len(rv.pts), rv.width_m / 2) for rv in rivers])
    tree = cKDTree(pts)
    out = []
    for ln in road_lines:
        ln = np.asarray(ln, float)
        seg = np.diff(ln, axis=0)
        L = np.hypot(*seg.T)
        for a, s, l in zip(ln[:-1], seg, L):
            n = max(1, int(l / (2.0 * C.M)))
            for f in np.linspace(0, 1, n + 1):
                p = a + f * s
                d, i = tree.query(p)
                if d < (half[i] + near_m) * C.M:
                    out.append((float(p[0]), float(p[1])))
    return out


def wet_ends(road_lines: list, rivers: list, near_m: float = 6.0) -> list:
    """The roads' ends over a river (within its half width + `near_m` of the centre line, as `crossings` counts):
    a crossing split between two roads there gets two half bridges, or one that ends in the water (review
    2026-11-07). [(x, y)]."""
    from scipy.spatial import cKDTree
    if not rivers or not road_lines:
        return []
    pts = np.concatenate([rv.pts for rv in rivers])
    half = np.concatenate([np.full(len(rv.pts), rv.width_m / 2) for rv in rivers])
    tree = cKDTree(pts)
    out = []
    for ln in road_lines:
        for p in (ln[0], ln[-1]):
            d, i = tree.query(np.asarray(p, float))
            if d < (half[i] + near_m) * C.M:
                out.append((float(p[0]), float(p[1])))
    return out
