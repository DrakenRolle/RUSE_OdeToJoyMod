"""How many hexes of D-Day's size are all land, part land, all water, on Europe's land raster (v1's cache; v2 is the
same frame at half the size, so a v2 hex of 226.8 m is 453.7 v1 metres)."""
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]   # the repository


def main():
    frac = np.load(ROOT / "build" / "landfrac.npy")   # (v1's cache, made by generator/build_map.py)
    rows, cols = frac.shape
    land = frac >= 0.5
    px = 45370.0 / cols * 0.5          # v2 game metres a sample (v1 45.37 km across -> v2 22.68 km)
    a = 226.831
    print("raster", frac.shape, "v2 m per sample %.2f" % px, "land share %.3f" % land.mean())
    W, H = cols * px, rows * px
    # hex centres
    hx = a * math.sqrt(3) / 2
    cnt = {"land": 0, "part": 0, "water": 0}
    part_land = []
    rng = np.random.default_rng(0)
    offs = []
    while len(offs) < 60:
        u, v = rng.uniform(-a / math.sqrt(3), a / math.sqrt(3)), rng.uniform(-a / 2, a / 2)
        if max(abs(u * math.cos(math.radians(t)) + v * math.sin(math.radians(t))) for t in (30, 90, 150)) < a / 2:
            offs.append((u, v))
    offs = np.array(offs)
    j = 0
    while j * hx < W:
        i = 0
        while i * a < H:
            cx, cy = j * hx, i * a + (a / 2 if j % 2 else 0)
            xs = np.clip(((cx + offs[:, 0]) / px).astype(int), 0, cols - 1)
            ys = np.clip(((cy + offs[:, 1]) / px).astype(int), 0, rows - 1)
            s = land[ys, xs].mean()
            if s >= 0.999:
                cnt["land"] += 1
            elif s <= 0.001:
                cnt["water"] += 1
            else:
                cnt["part"] += 1
                part_land.append(s)
            i += 1
        j += 1
    hexkm2 = a * a * math.sqrt(3) / 2 / 1e6
    print(cnt, "hex km2 %.4f" % hexkm2, "land km2 (all-land hexes) %.0f" % (cnt["land"] * hexkm2),
          "part-hex land km2 %.0f" % (sum(part_land) * hexkm2))
    print("part hexes by land share:", np.histogram(part_land, [0, .25, .5, .75, .9, 1])[0])
main()
