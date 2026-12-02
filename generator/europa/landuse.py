"""The ground's look: land cover (ESA WorldCover) cut into areas, each laid with one of D-Day's own ground swatches
(rusemod.groundtex palette "dday": wheat, ploughed, green_crop with rows; grass, dark_grass, light_grass, earth,
dark_earth, sand, mud, forest_floor, rock) by one texture stroke painting only within it (the relief's area picture,
rusemod.relief.area_clip), the way rusemod.realplace lays a real place.

Areas: the farmland is cut into fields FIELD_M across (jittered Voronoi cells, each its own crop and row direction:
D-Day's bocage, at the map's scale); grass likewise into meadows; every other class into its connected patches cut
into blocks of at most BLOCK_M. Mountains: rock where the ground is steep or high, snow (a paint) on glaciers and the
highest peaks. North of the Mediterranean bare land is rock, south of it sand.

The area picture is exactly 3:2 (square pixels over the whole map, as `within` needs), rows from the south.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import config as C
from . import geo
from . import landcover as L

AREA_COLS, AREA_ROWS = 4608, 3072      # 9.85 game m a pixel
FIELD_M = 190.0                        # game metres across a field
MEADOW_M = 260.0
BLOCK_M = 900.0                        # other patches cut into blocks at most this big
ROCK_SLOPE_DEG = 24.0
ROCK_REAL_M = 2300.0                   # bare rock above this (real metres) where no forest
SNOW_REAL_M = 3100.0
SNOW = "#e9edf0"
SMOOTH_PX = 5                          # the land cover's majority filter (pixels)
MIN_PX = 60                            # an area of fewer pixels joins the one beside it (60 px: 0.006 km² game)

CROPS = ("wheat", "ploughed", "green_crop", "wheat", "ploughed")
GRASS = ("grass", "light_grass", "grass", "dark_grass")
DRY = ("sand", "sand", "earth", "sand", "dark_earth")
DESERT_CROPS = ("wheat", "earth", "ploughed", "sand")


@dataclass
class AreaPlan:
    number: int
    swatch: str            # a dday swatch, or "" for a paint
    colour: str = ""       # a paint's colour
    turn: float = 0.0      # a field's rows (degrees)
    box: tuple = ()        # x0, y0, x1, y1 map units


def _cells(mask: np.ndarray, size_px: float, seed: int) -> np.ndarray:
    """Jittered-grid Voronoi cell numbers (1..n) over `mask` (0 outside)."""
    rng = np.random.default_rng(seed)
    rows, cols = mask.shape
    gy = np.arange(size_px / 2, rows, size_px)
    gx = np.arange(size_px / 2, cols, size_px)
    py, px = np.meshgrid(gy, gx, indexing="ij")
    pts = np.stack([py.ravel(), px.ravel()], axis=1) + rng.uniform(-0.4, 0.4, (py.size, 2)) * size_px
    tree = cKDTree(pts)
    ry, rx = np.nonzero(mask)
    _d, idx = tree.query(np.stack([ry, rx], axis=1))
    out = np.zeros(mask.shape, np.int32)
    out[ry, rx] = idx + 1
    return out


def make(lc: np.ndarray, land: np.ndarray, real_elev: np.ndarray, slope_deg: np.ndarray, south_of: np.ndarray,
         log=print, desert: np.ndarray | None = None, towns: np.ndarray | None = None) -> tuple[np.ndarray, list[AreaPlan]]:
    """All inputs on the area grid (north row first). Returns (area numbers uint16 north row first, plans).
    `desert`: North Africa and the Middle East (design decision, 2026-11-07: their towns sandy): their steppe, scrub,
    bare land and towns laid with sand and earth, their fields half earth. `towns`: the towns' ground (earth; sand in the
    desert)."""
    px_m = (C.MAP_W / C.M) / AREA_COLS
    kind = np.full(lc.shape, "", dtype=object)
    cls = np.where(land, lc, 0)
    cls = np.where(land & (cls == 0), L.GRASS, cls)              # land WorldCover has no tile for: grass
    cls = np.where(land & (cls == L.WATER), L.WETLAND, cls)      # its water on Natural Earth's land: marsh
    cls = L.majority(cls, SMOOTH_PX)                             # the land cover's speckle smoothed away
    rock = land & (cls != L.TREE) & ((slope_deg >= ROCK_SLOPE_DEG) | (real_elev >= ROCK_REAL_M))
    snow = land & ((cls == L.SNOW) | (real_elev >= SNOW_REAL_M))
    desert = np.zeros(lc.shape, bool) if desert is None else desert & land
    towns = np.zeros(lc.shape, bool) if towns is None else towns & land & ~snow
    dry = desert & ~towns & ~snow & ~np.isin(cls, (L.TREE, L.MANGROVE, L.CROP, L.WETLAND))
    groups = {
        "town": towns & ~desert,
        "desert_town": towns & desert,
        "dry": dry,
        "desert_crop": desert & ~towns & (cls == L.CROP) & ~rock & ~snow,
        "crop": land & ~desert & ~towns & (cls == L.CROP) & ~rock & ~snow,
        "grass": land & ~desert & ~towns & np.isin(cls, (L.GRASS, L.MOSS)) & ~rock & ~snow,
        "forest": land & ~towns & np.isin(cls, (L.TREE, L.MANGROVE)) & ~snow,
        "shrub": land & ~desert & ~towns & (cls == L.SHRUB) & ~rock & ~snow,
        "built": land & ~desert & ~towns & (cls == L.BUILT) & ~rock & ~snow,
        "bare": land & ~desert & ~towns & (cls == L.BARE) & ~rock & ~snow,
        "wet": land & ~towns & (cls == L.WETLAND) & ~rock & ~snow,
        "rock": rock & ~snow & ~towns & ~dry,
        "snow": snow,
    }
    areas = np.zeros(lc.shape, np.int32)
    plans: list[AreaPlan] = []
    rng = np.random.default_rng(2026)
    nxt = 1

    def add(labels: np.ndarray, pick):
        nonlocal nxt
        n = int(labels.max())
        if n == 0:
            return
        objs = ndimage.find_objects(labels)
        for k, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            sw, colour, turn = pick(k, sl)
            areas[sl][labels[sl] == k] = nxt
            plans.append(AreaPlan(nxt, sw, colour, turn, sl))
            nxt += 1

    def blocks(mask: np.ndarray, size_m: float) -> np.ndarray:
        """Connected patches cut on a grid of size_m."""
        lab, _n = ndimage.label(mask)
        b = int(round(size_m / px_m))
        rows, cols = mask.shape
        gy, gx = np.meshgrid(np.arange(rows) // b, np.arange(cols) // b, indexing="ij")
        key = (lab.astype(np.int64) * 1_000_003 + gy * 4096 + gx) * mask
        _u, inv = np.unique(key, return_inverse=True)
        inv = inv.reshape(mask.shape).astype(np.int32)
        return inv if (key == 0).any() else inv + 1       # 0 (outside the mask) stays 0: it sorts first

    add(_cells(groups["crop"], FIELD_M / px_m, 1),
        lambda k, sl: (CROPS[rng.integers(len(CROPS))], "", float(rng.uniform(0, 180))))
    add(_cells(groups["grass"], MEADOW_M / px_m, 2), lambda k, sl: (GRASS[rng.integers(len(GRASS))], "", 0.0))
    add(blocks(groups["forest"], BLOCK_M), lambda k, sl: ("forest_floor", "", 0.0))
    add(blocks(groups["town"], BLOCK_M), lambda k, sl: ("earth", "", 0.0))
    add(blocks(groups["desert_town"], BLOCK_M), lambda k, sl: ("sand", "", 0.0))
    add(_cells(groups["dry"], MEADOW_M * 1.6 / px_m, 3), lambda k, sl: (DRY[rng.integers(len(DRY))], "", 0.0))
    add(_cells(groups["desert_crop"], FIELD_M / px_m, 4),
        lambda k, sl: (DESERT_CROPS[rng.integers(len(DESERT_CROPS))], "", float(rng.uniform(0, 180))))
    add(blocks(groups["shrub"], BLOCK_M), lambda k, sl: ("dark_grass", "", 0.0))
    add(blocks(groups["built"], BLOCK_M), lambda k, sl: ("earth", "", 0.0))
    add(blocks(groups["wet"], BLOCK_M), lambda k, sl: ("mud", "", 0.0))
    bare_s = groups["bare"] & south_of
    add(blocks(bare_s, BLOCK_M), lambda k, sl: ("sand", "", 0.0))
    add(blocks(groups["bare"] & ~south_of, BLOCK_M), lambda k, sl: ("rock", "", 0.0))
    add(blocks(groups["rock"], BLOCK_M), lambda k, sl: ("rock", "", 0.0))
    add(blocks(groups["snow"], BLOCK_M), lambda k, sl: ("", SNOW, 0.0))
    # fragments merged into the area beside them (by nearest pixel), then the areas numbered again from 1
    counts = np.bincount(areas.ravel())
    small = (counts < MIN_PX)
    small[0] = False
    frag = small[areas]
    if frag.any():
        keep = (areas > 0) & ~frag
        _d, (ri, ci) = ndimage.distance_transform_edt(~keep, return_indices=True)
        areas = np.where(frag, areas[ri, ci], areas)
    used = np.unique(areas)
    used = used[used > 0]
    renum = np.zeros(nxt + 1, np.int32)
    renum[used] = np.arange(1, len(used) + 1)
    areas = renum[areas]
    objs = ndimage.find_objects(areas)
    by_old = {p.number: p for p in plans}
    plans = [AreaPlan(int(renum[o]), by_old[o].swatch, by_old[o].colour, by_old[o].turn, objs[renum[o] - 1])
             for o in used]
    nxt = len(plans) + 1
    if nxt > 65535:
        raise ValueError(f"{nxt - 1} areas: a relief's area picture holds 65,535 at most")
    # boxes in map units (north row first: row r spans y r..r+1 pixels)
    cw, ch = C.MAP_W / AREA_COLS, C.MAP_H / AREA_ROWS
    for p in plans:
        rs, cs = p.box
        p.box = (cs.start * cw, rs.start * ch, cs.stop * cw, rs.stop * ch)
    log(f"ground: {len(plans)} areas (" + ", ".join(f"{g} {int(m.sum())} px" for g, m in groups.items()) + ")")
    return areas.astype(np.uint16), plans
