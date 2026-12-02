"""Woods, towns and farms (scenery.toml [[section]]s) and the cover that hides infantry in them (cover.toml).

Woods: D-Day's own wood squares (dday.py), copied whole (trees, the plants and stones under them) and placed on a
grid WOOD_PITCH_M apart wherever Europe's land cover is mostly forest, turned a quarter at a time, never on a road or
in a town. Their cover (units there are hidden and ambush, as in every wood of the game: cover.toml's "cover" layer,
proven in the game) is painted as squares merged up a quadtree, so a big forest is a few big squares.

Towns (design decision, 2026-11-07: "set up infantry hideouts in the towns"): each town is made of D-Day's own
town tiles (listed buildings, stacked storeys and roofs kept): a metropolis a city tile and a ring of town tiles, a
big city a city tile and three town tiles, a city a town tile and villages, a town a village and a farm. The whole
town is cover, so infantry in it are hidden: the town is their hideout. Buildings are drawn only (not solid): the
movement graph has no room for thousands of building blocks on a map this size (it holds 65,535 list entries, and
the 36 x 24 lattice already takes 43,604; the scenery read measured 8,000 house blocks as its limit).

Farms: D-Day's farm tiles along the roads through the farmland.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import config as C

WOOD_PITCH_M = 200.0
WOOD_LAYERS = ("trees",)       # the trees alone: with their plants and stones D-Day's woods put 38 M objects on the
                               # map (D-Day itself: 15 M); the forest floor is the ground's own texture
FOREST_SHARE = 0.55            # a wood tile goes where at least this share of its square is forest
WOOD_ROAD_CLEAR_M = 95.0       # no wood tile's middle this near a road (its trees would stand on it)
TOWN_LAYOUT = {                # rank: (middle tile kind, ring tile kind, ring count, cover radius m)
    0: ("city", "town", 6, 500.0),
    1: ("city", "town", 3, 430.0),
    2: ("town", "village", 2, 340.0),
    3: ("village", "farm", 1, 230.0),
}
RING_M = 300.0                 # the ring tiles' middles from the town's middle (the tiles are 300 m)
FARM_SPACING_M = 1100.0
FARM_FROM_ROAD_M = (60.0, 160.0)


TILE_HALF_DIAG_M = 225.0       # a town tile's objects reach this far from its middle (300 m squares, turned)
WOOD_HALF_DIAG_M = 120.0       # a wood tile's (160 m squares)


def _inside(x: float, y: float, margin_m: float) -> bool:
    """Whether a tile at (x, y) keeps all of itself on the map (the scenery grid ends at its edge)."""
    m = margin_m * C.M
    return m < x < C.MAP_W - m and m < y < C.MAP_H - m


def _h(*vals) -> int:
    return zlib.crc32(repr(vals).encode())


@dataclass
class Scenery:
    sections: list               # rusemod.scenery.SectionArea
    cover: list                  # rusemod.cover.Paint
    town_radius: dict            # town name_en -> radius (map units)
    notes: list


def _grid_value(arr: np.ndarray, x: float, y: float) -> float:
    rows, cols = arr.shape
    c = min(cols - 1, max(0, int(x / C.MAP_W * cols)))
    r = min(rows - 1, max(0, int(y / C.MAP_H * rows)))
    return arr[r, c]


DESERT_LAYOUT = {              # a desert town (North Africa, the Middle East) in the North African campaign's tiles
    0: ("town", "town", 4, 450.0),
    1: ("town", "town", 3, 430.0),
    2: ("town", "village", 2, 340.0),
    3: ("village", "village", 1, 230.0),
}
LANDMARKS = ("El_Djem",)       # one of a kind: not repeated in every town


def make(dd: dict, towns: list, forest: np.ndarray, land: np.ndarray, road_dist_m: np.ndarray,
         farmland: np.ndarray, reachable: np.ndarray, log=print, africa: dict | None = None,
         is_desert=lambda t: False) -> Scenery:
    """`forest`, `land`, `farmland`, `reachable` (ground units' land), `road_dist_m` (game metres to the nearest road):
    rasters over the map, north row first, any size."""
    from rusemod.cover import Paint
    from rusemod.scenery import SectionArea
    notes = []
    sections: list = []
    cover: list = []
    # --- towns ---
    tiles = dd["tiles"]
    places: dict[tuple, list] = {}
    radius = {}
    town_xy = []
    if africa:
        for kind, ts in africa["tiles"].items():
            for tl in ts:
                tl["objects"] = [o for o in tl["objects"] if not any(k in o[0] for k in LANDMARKS)]
    n_desert = 0
    for t in towns:
        if not _grid_value(reachable, t.x, t.y):
            continue
        rank = 1 if (t.capital and t.rank > 1) else t.rank
        desert = bool(africa) and is_desert(t)
        n_desert += desert
        mid, ring, n_ring, r_m = (DESERT_LAYOUT if desert else TOWN_LAYOUT)[rank]
        set_tiles = africa["tiles"] if desert else tiles
        prefix = "af-" if desert else ""
        h = _h(t.name, t.x)
        spin = (h % 360)
        layout = [(mid, 0.0, 0.0)]
        for k in range(n_ring):
            a = np.radians(spin + 360.0 * k / n_ring)
            layout.append((ring, np.cos(a) * RING_M * C.M, np.sin(a) * RING_M * C.M))
        for j, (kind, dx, dy) in enumerate(layout):
            x, y = t.x + dx, t.y + dy
            if not _inside(x, y, TILE_HALF_DIAG_M) or _grid_value(land, x, y) < 0.5:
                continue
            variant = _h(t.name, j) % len(set_tiles[kind])
            places.setdefault((prefix + kind, variant), []).append((float(x), float(y),
                                                                   float((h // 7 + 90 * j) % 360)))
        radius[t.name_en] = r_m * C.M
        town_xy.append((t.x, t.y, r_m * C.M))
        cover.append(Paint(float(t.x), float(t.y), r_m * C.M, "cover"))
    # --- farms along the roads through farmland ---
    rows, cols = farmland.shape
    cand = np.argwhere(farmland & (road_dist_m >= FARM_FROM_ROAD_M[0]) & (road_dist_m <= FARM_FROM_ROAD_M[1])
                       & reachable)
    rng = np.random.default_rng(1957)
    rng.shuffle(cand)
    farms = []
    txy = np.array([(x, y) for x, y, _r in town_xy]) if town_xy else np.empty((0, 2))
    tr = np.array([r for _x, _y, r in town_xy]) if town_xy else np.empty(0)
    for r, c in cand:
        x, y = (c + 0.5) / cols * C.MAP_W, (r + 0.5) / rows * C.MAP_H
        if len(txy) and (np.hypot(txy[:, 0] - x, txy[:, 1] - y) < tr + 250 * C.M).any():
            continue
        if farms and np.min(np.hypot(*(np.asarray(farms) - [x, y]).T)) < FARM_SPACING_M * C.M:
            continue
        if not _inside(x, y, TILE_HALF_DIAG_M):
            continue
        farms.append((x, y))
        variant = _h(int(x), int(y)) % len(tiles["farm"])
        places.setdefault(("farm", variant), []).append((float(x), float(y), float(_h(int(y)) % 360)))
    for (kind, variant), pl in sorted(places.items()):
        src = africa["tiles"][kind[3:]] if kind.startswith("af-") else tiles[kind]
        objs = tuple(tuple(o) for o in src[variant]["objects"])
        sections.append(SectionArea(f"{kind}-{variant}", 0.0, 0.0, 0.0, tuple(pl), objects=objs))
    n_town_places = sum(len(v) for (k, _v), v in places.items() if k != "farm")
    # --- woods ---
    pitch = WOOD_PITCH_M * C.M
    nx, ny = int(C.MAP_W // pitch), int(C.MAP_H // pitch)
    frows, fcols = forest.shape
    # forest share over each pitch square
    fy = (np.arange(ny + 1) * pitch / C.MAP_H * frows).astype(int)
    fx = (np.arange(nx + 1) * pitch / C.MAP_W * fcols).astype(int)
    csum = np.pad(forest.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    share = ((csum[fy[1:]][:, fx[1:]] - csum[fy[:-1]][:, fx[1:]] - csum[fy[1:]][:, fx[:-1]] + csum[fy[:-1]][:, fx[:-1]])
             / np.maximum(np.outer(np.diff(fy), np.diff(fx)), 1))
    woods = dd["woods"]
    wplaces: dict[int, list] = {}
    on = np.zeros((ny, nx), bool)
    for j in range(ny):
        for i in range(nx):
            if share[j, i] < FOREST_SHARE:
                continue
            x, y = (i + 0.5) * pitch, (j + 0.5) * pitch
            if not _inside(x, y, WOOD_HALF_DIAG_M):
                continue
            if _grid_value(road_dist_m, x, y) < WOOD_ROAD_CLEAR_M or not _grid_value(land, x, y):
                continue
            if len(txy) and (np.hypot(txy[:, 0] - x, txy[:, 1] - y) < tr + 60 * C.M).any():
                continue
            h = _h(i, j)
            wplaces.setdefault(h % len(woods), []).append((float(x), float(y), float(90 * (h // 11 % 4))))
            on[j, i] = True
    for k, pl in sorted(wplaces.items()):
        w = woods[k]
        sections.append(SectionArea(f"wood-{k}", float(w["sx"]), float(w["sy"]), float(dd["wood_side"]), tuple(pl),
                                    layers=WOOD_LAYERS))
    # forest cover, merged up a quadtree (a square of 2^k pitches when all of it is wood)
    n_sq = 0
    level = on.copy()
    size = 1
    taken = np.zeros_like(on)
    while size <= 16:
        h2, w2 = level.shape[0] // 2, level.shape[1] // 2
        if size < 16 and h2 and w2:
            up = level[:2 * h2:2, :2 * w2:2] & level[1:2 * h2:2, :2 * w2:2] & level[:2 * h2:2, 1:2 * w2:2] \
                & level[1:2 * h2:2, 1:2 * w2:2]
        else:
            up = np.zeros((h2, w2), bool)
        # the squares of this size not part of a bigger one
        cover_here = level.copy()
        if up.size:
            big = np.kron(up, np.ones((2, 2), bool))
            cover_here[:big.shape[0], :big.shape[1]] &= ~big
        for j, i in np.argwhere(cover_here):
            x, y = (i + 0.5) * pitch * size, (j + 0.5) * pitch * size
            cover.append(Paint(float(x), float(y), pitch * size / 2.0, "cover", square=True))
            n_sq += 1
        level, size = up, size * 2
        if not level.any():
            break
    wood_places = sum(len(v) for v in wplaces.values())
    trees = sum(len(v) * woods[k]["trees"] for k, v in wplaces.items())
    notes.append(f"towns: {len(radius)} towns ({n_desert} in the desert, North African buildings) of "
                 f"{n_town_places} tiles; farms: {len(farms)}; woods: {wood_places:,} "
                 f"tiles (~{trees / 1e6:.1f} M trees); cover: {len(radius)} town circles, {n_sq:,} forest squares")
    log(notes[-1])
    return Scenery(sections, cover, radius, notes)
