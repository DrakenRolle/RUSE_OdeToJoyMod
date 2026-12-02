"""How much of the movement graph's 16-bit room the sea and the lakes take, measured with the engine's own steps
(rusemod.nav.water_blocks over the water, Graph.block on the lattice bigmap makes), on the generator's land mask:

    python nav_budget.py [pitch_m] [min_island_km2] [smooth_px]

Prints the graph's circles, links and list entries after the water's blocks (each at most 65,535), or the NavError."""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy import ndimage

from europa import config as C, relief

T0 = time.time()


def land_mask(min_island_km2: float, smooth_px: int, cols: int = relief.COLS, rows: int = relief.ROWS) -> np.ndarray:
    frac = relief.land_fraction(cols, rows, lakes_as_land=False)
    land = frac >= 0.5
    if smooth_px:
        st = np.ones((2 * smooth_px + 1, 2 * smooth_px + 1), bool)
        land = ndimage.binary_closing(ndimage.binary_opening(land, st), st)
    lab, n = ndimage.label(land, np.ones((3, 3), bool))
    sizes = ndimage.sum(land, lab, range(1, n + 1))
    px_km2 = ((C.MAP_W / C.M) / cols / 1000.0) ** 2
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes * px_km2 * (C.SCALE ** 2) >= min_island_km2      # real km²
    keep[1 + int(np.argmax(sizes))] = True
    return keep[lab]


def main() -> int:
    from rusemod.bigmap import lattice
    from rusemod.nav import Graph, NavError, water_blocks
    pitch = float(sys.argv[1]) if len(sys.argv) > 1 else 560.0
    min_km2 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    smooth = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    land = land_mask(min_km2, smooth)
    rows, cols = land.shape
    lab, n = ndimage.label(land, np.ones((3, 3), bool))
    print(f"[{time.time() - T0:5.0f}s] land pieces {n}, pitch {pitch:.0f} m, islands >= {min_km2:g} km² real, "
          f"smooth {smooth} px")

    def wet(x, y):
        c = min(cols - 1, max(0, int(x / C.MAP_W * cols)))
        r = min(rows - 1, max(0, int(y / C.MAP_H * rows)))
        return not land[r, c]
    raw, nc, nl = lattice((C.MAP_W, C.MAP_H), pitch)
    g = Graph.read(raw)
    zones, _ = water_blocks(lambda x, y: False, wet, [(C.MAP_W / 2, C.MAP_H / 2, 0.71 * max(C.MAP_W, C.MAP_H))])
    print(f"[{time.time() - T0:5.0f}s] lattice {nc} circles {nl} links; {len(zones)} water blocks")
    try:
        c = g.block(zones)
        print(f"[{time.time() - T0:5.0f}s] after the water: circles {len(g.circles) - 1}, links {len(g.links)}, "
              f"lists {len(g.lists)} (each at most 65,535); {dict((k, c[k]) for k in c if isinstance(c[k], int))}")
    except NavError as exc:
        print(f"[{time.time() - T0:5.0f}s] NavError: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
