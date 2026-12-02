"""The sectors (ruse-card areas) as a raster of the frame: every pixel, land and sea, in exactly one sector, and each
sector ONE 8-connected piece (the game's scenario holds one outline a sector; rusemod.sectors keeps a sector's
biggest piece only and hands the rest to a neighbour, so we decide that ourselves, the same way, with islands joined
to their mainland first).

Steps:
  1. countries (Natural Earth, Germany's view) drawn with their sector number (sectors_plan); land Natural Earth
     has no country for goes to the nearest sector;
  2. exclaves handed over (Kaliningrad to the Baltic States);
  3. the sea split among the sectors by nearest land (a Voronoi of the coasts);
  4. each island of at least ISLAND_KM2 that ends up apart from its sector's main piece gets a corridor of sea, the
     shortest straight line of sea from it to the main piece;
  5. every piece but each sector's biggest goes to the sector it shares the most border with (repeated until none).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import config as C
from . import geo
from . import project as P
from .sectors_plan import SECTORS, SECTOR_OF

NONE = 255
ISLAND_KM2 = 1500.0                 # islands at least this big (real km²) are joined to their own sector
EIGHT = np.ones((3, 3), bool)
KALININGRAD = (20.5, 54.7)          # lon, lat inside Russia's Kaliningrad exclave


def country_raster(grid: geo.Grid) -> tuple[np.ndarray, list[str]]:
    from PIL import Image
    img = Image.new("L", (grid.cols, grid.rows), NONE)
    unknown = []
    ids = [s[0] for s in SECTORS]
    for f in geo.load(C.COUNTRIES):
        a3 = f["properties"]["ADM0_A3"]
        polys = geo.polygons(f)
        if not polys:
            continue
        sid = SECTOR_OF.get(a3)
        if sid is None:
            unknown.append(f"{a3} {f['properties']['NAME']}")
            continue
        geo.fill_polygons(grid, polys, ids.index(sid), img=img)
    return np.array(img), unknown


def _pixel(grid: geo.Grid, lon: float, lat: float) -> tuple[int, int]:
    mx, my = P.lonlat_to_map(lon, lat)
    cw, ch = grid.cell
    return int(float(my) / ch), int(float(mx) / cw)


def make(grid: geo.Grid, land: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """The sector number of every pixel (uint8), and notes."""
    notes = []
    sec, unknown = country_raster(grid)
    if unknown:
        notes.append("countries in the frame with no sector (their land goes to the nearest): " + ", ".join(unknown))
    ids = [s[0] for s in SECTORS]
    # 2. Kaliningrad
    r, c = _pixel(grid, *KALININGRAD)
    rus = ids.index("RUS")
    lab, _n = ndimage.label(sec == rus, EIGHT)
    if lab[r, c]:
        sec[lab == lab[r, c]] = ids.index("BALTIC")
        notes.append("Kaliningrad goes to the Baltic States' sector")
    # 1b + 3. everything without a sector (sea, land NE has no country for) goes to the nearest sector
    have = sec != NONE
    _d, (ri, ci) = ndimage.distance_transform_edt(~have, return_indices=True)
    sec = sec[ri, ci]
    # 4. islands joined
    km2 = (C.X1 - C.X0) * (C.Y1 - C.Y0) / (grid.cols * grid.rows)
    for s in range(len(SECTORS)):
        notes += _join_islands(sec, land, s, km2, ids[s])
    # 5. stray pieces to the neighbour with most shared border
    for _round in range(20):
        moved = 0
        for s in range(len(SECTORS)):
            moved += _strays(sec, s)
        if not moved:
            break
    return sec, notes


def _join_islands(sec: np.ndarray, land: np.ndarray, s: int, km2: float, name: str) -> list[str]:
    notes = []
    mine = sec == s
    lab, n = ndimage.label(mine, EIGHT)
    if n <= 1:
        return notes
    sizes = ndimage.sum(mine, lab, range(1, n + 1))
    main = int(np.argmax(sizes)) + 1
    main_pts = np.argwhere(lab == main)
    for k in range(1, n + 1):
        if k == main:
            continue
        isl_land = (lab == k) & land
        if isl_land.sum() * km2 < ISLAND_KM2:
            continue
        pts = np.argwhere(isl_land)
        cy, cx = pts.mean(axis=0)
        # the main piece's pixel nearest the island's middle, then the island's pixel nearest that
        j = int(np.argmin((main_pts[:, 0] - cy) ** 2 + (main_pts[:, 1] - cx) ** 2))
        ty, tx = main_pts[j]
        i = int(np.argmin((pts[:, 0] - ty) ** 2 + (pts[:, 1] - tx) ** 2))
        sy, sx = pts[i]
        steps = int(max(abs(ty - sy), abs(tx - sx))) + 1
        ys = np.rint(np.linspace(sy, ty, steps * 2)).astype(int)
        xs = np.rint(np.linspace(sx, tx, steps * 2)).astype(int)
        crossed_land = land[ys, xs] & (sec[ys, xs] != s)
        if crossed_land.any():
            notes.append(f"{name}: an island of {isl_land.sum() * km2:.0f} km² can't be joined across the sea "
                         f"(land of another sector in the way); it goes to a neighbour")
            continue
        for dy in (0, 1):   # two pixels wide, so the corridor is 8- and 4-connected
            sec[np.clip(ys + dy, 0, sec.shape[0] - 1), xs] = s
        notes.append(f"{name}: an island of {isl_land.sum() * km2:.0f} km² joined by a sea corridor of {steps} px")
    return notes


def _strays(sec: np.ndarray, s: int) -> int:
    mine = sec == s
    lab, n = ndimage.label(mine, EIGHT)
    if n <= 1:
        return 0
    sizes = ndimage.sum(mine, lab, range(1, n + 1))
    main = int(np.argmax(sizes)) + 1
    moved = 0
    for k in range(1, n + 1):
        if k == main:
            continue
        piece = lab == k
        ring = ndimage.binary_dilation(piece, EIGHT) & ~piece
        nb = sec[ring]
        nb = nb[nb != s]
        if not len(nb):
            continue
        sec[piece] = np.bincount(nb).argmax()
        moved += 1
    return moved


def check(sec: np.ndarray) -> list[str]:
    """Every sector one piece, every pixel in a sector."""
    bad = []
    for s in range(len(SECTORS)):
        _lab, n = ndimage.label(sec == s, EIGHT)
        if n != 1:
            bad.append(f"{SECTORS[s][0]}: {n} pieces")
    if (sec == NONE).any():
        bad.append("pixels in no sector")
    return bad
