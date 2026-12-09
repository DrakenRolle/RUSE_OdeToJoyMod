"""The sea and the lakes kept from ground units by the mod's own movement blocks (movement.toml [[block]]), along a
coast made simpler than the one drawn.

Why: the build blocks new water itself (rusemod.nav.water_blocks), following the drawn coast with circles down to a
few metres, and gives the ground round every block back in small pieces; Europe's coast at this scale asks the
movement graph for more than its 16-bit lists hold (measured: generator/nav_budget.py). So the water is drawn as a
thin layer for the movement (a whole-map water stroke with block = false: the build leaves it to the mod) and the mod
blocks it on its own terms:

  - the walkable land: Natural Earth's land (with the causeways), every piece but the mainland made water too (no
    ground unit could reach it: the build leaves cut-off ground out anyway), the land grown by SURF_M into the water
    (a strip of shallow water units may stand in, so a causeway is never cut);
  - the blocked water: everything else, opened by SMOOTH_M (water narrower than twice that, fjords and straits, is
    land to units) and closed again;
  - covered by circles, biggest first: each where the water reaches at least its radius round its middle, on a grid
    of 1.25 radii, never on a place a bigger circle holds.

The water at the map's edge goes on past it (EDGE_M): the movement graphs reach past the edge, and blocks that stopped
short of it left open sea along every edge (100 % walkable within 100 m of it, 87 % at 100-200 m, on the main piece:
review 2026-11-08). The smoothing had eaten a strip of SMOOTH_M along the edges as if the land lay past them.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import config as C

SURF_M = 30.0                    # (60 until v0.1.0: with SMOOTH_M 140, every strait narrower than ~280 m, about 55 km
SMOOTH_M = 60.0                  # real, was ground to units: "units can cross the sea", playtest 2026-12-09)
RADII_M = (1600.0, 800.0, 400.0, 200.0, 110.0, 60.0)
LAKE_RADII_M = (200.0, 110.0, 60.0, 35.0)   # a lake's own circles: narrow lakes (Geneva is ~140 m across) stay closed
EDGE_M = 300.0                   # the water at the map's edge taken this far on past it (as its edge row and column):
#                                  the grown movement graphs' circles reach up to 270 m past the edge (bigmap's lattice
#                                  of 225 m circles, 300 m apart: the south row's middles 42 m past it), and a block's
#                                  refill fills what they gave up there


def blocked_water(land: np.ndarray, reachable: np.ndarray, px_m: float) -> np.ndarray:
    """Water units can't use (bool, the grid of `land`): see the module's note. The smoothing takes the water on past
    the map's edge, as its edge samples are, so it eats nothing along the edge."""
    walk = reachable.copy()
    surf = max(1, int(round(SURF_M / px_m)))
    walk = ndimage.binary_dilation(walk, iterations=surf) | walk
    sm = max(1, int(round(SMOOTH_M / px_m)))
    disk = np.hypot(*np.mgrid[-sm:sm + 1, -sm:sm + 1]) <= sm
    pad = sm + 1
    water = np.pad(~walk, pad, mode="edge")
    water = ndimage.binary_closing(ndimage.binary_opening(water, disk), disk)
    return water[pad:-pad, pad:-pad]


def circles(water: np.ndarray, px_m: float, radii=None) -> list[tuple[float, float, float]]:
    """Circles (x, y, r map units) covering `water` (bool, north row first over the map), radii `radii` (game m), and
    its edge samples' water EDGE_M on past the map's edge (their middles may lie past it)."""
    radii = RADII_M if radii is None else radii
    pad = int(np.ceil(EDGE_M / px_m))
    water = np.pad(water, pad, mode="edge")
    rows, cols = water.shape
    dist = ndimage.distance_transform_edt(water) * px_m          # game metres to the nearest walkable sample
    covered = np.zeros(water.shape, bool)
    out = []
    yy, xx = np.mgrid[0:rows, 0:cols]
    cols0, rows0 = cols - 2 * pad, rows - 2 * pad              # the map's own samples
    for r_m in radii:
        step = max(1, int(round(1.25 * r_m / px_m)))
        r_px = r_m / px_m
        for j in range(step // 2, rows, step):
            for i in range(step // 2, cols, step):
                if dist[j, i] < r_m * 0.98 or covered[j, i]:
                    continue
                out.append(((i - pad + 0.5) / cols0 * C.MAP_W, (j - pad + 0.5) / rows0 * C.MAP_H, r_m * C.M))
                j0, j1 = max(0, int(j - r_px)), min(rows, int(j + r_px) + 1)
                i0, i1 = max(0, int(i - r_px)), min(cols, int(i + r_px) + 1)
                covered[j0:j1, i0:i1] |= (yy[j0:j1, i0:i1] - j) ** 2 + (xx[j0:j1, i0:i1] - i) ** 2 <= r_px ** 2
    return out
