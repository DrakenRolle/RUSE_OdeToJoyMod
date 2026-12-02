"""The movement graph's room with the mod's own sea blocks (europa.seablocks) instead of the build's water blocks:

    python nav_budget2.py [pitch_m] [surf_m] [smooth_m] [smallest_radius_m]
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy import ndimage

from europa import config as C, relief, seablocks

T0 = time.time()


def main() -> int:
    from rusemod.bigmap import lattice
    from rusemod.nav import Block, Graph, NavError
    pitch = float(sys.argv[1]) if len(sys.argv) > 1 else 560.0
    seablocks.SURF_M = float(sys.argv[2]) if len(sys.argv) > 2 else seablocks.SURF_M
    seablocks.SMOOTH_M = float(sys.argv[3]) if len(sys.argv) > 3 else seablocks.SMOOTH_M
    smallest = float(sys.argv[4]) if len(sys.argv) > 4 else seablocks.RADII_M[-1]
    least = float(sys.argv[5]) * C.M if len(sys.argv) > 5 else 1280.0
    seablocks.RADII_M = tuple(r for r in seablocks.RADII_M if r >= smallest)
    cols, rows = relief.COLS, relief.ROWS
    frac = relief.land_fraction(cols, rows, lakes_as_land=False)
    land = frac >= 0.5
    lab, n = ndimage.label(land, np.ones((3, 3), bool))
    sizes = ndimage.sum(land, lab, range(1, n + 1))
    reach = lab == (1 + int(np.argmax(sizes)))
    px_m = (C.MAP_W / C.M) / cols
    water = seablocks.blocked_water(land, reach, px_m)
    zones = seablocks.circles(water, px_m)
    walk_lost = (reach & water).sum() * px_m ** 2 / 1e6
    print(f"[{time.time() - T0:5.0f}s] pitch {pitch:.0f} surf {seablocks.SURF_M:.0f} smooth {seablocks.SMOOTH_M:.0f} "
          f"radii {seablocks.RADII_M} least {least / C.M:.0f} m: {len(zones)} blocks; mainland lost to the smoothing {walk_lost:.2f} km² game",
          flush=True)
    raw, nc, nl = lattice((C.MAP_W, C.MAP_H), pitch)
    g = Graph.read(raw)
    try:
        c = g.block([(x, y, r) for x, y, r in zones], least=least)
        print("counts", c)
        print(f"[{time.time() - T0:5.0f}s] after the sea: circles {len(g.circles) - 1}, links {len(g.links)}, "
              f"lists {len(g.lists)} (each at most 65,535); parts {len(g.parts())}", flush=True)
    except NavError as exc:
        print(f"[{time.time() - T0:5.0f}s] NavError: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
