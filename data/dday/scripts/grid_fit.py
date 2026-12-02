import os
from pathlib import Path
import numpy as np
OUT = Path(__file__).parent
def main():
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.scenery import Scenery, GRID_CELL, GRID_RECORD
    from rusemod.tms import Tms
    from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
    arc = Edat.open(str(find_pack(game_dir(), "DataMapM04_Cotentin_v09.dat")))
    t = Tms(bytes(arc.read(arc.find("output\highdef.tms"))))
    sc = Scenery((OUT / "dday_scenery.bin").read_bytes())
    level = 1
    w, h = sc.grid_dims[2], sc.grid_dims[3]
    off, n = sc.grids[level]
    g = np.frombuffer(sc.raw[off:off + n], np.uint8).reshape(w, h, 5).astype(np.int64)
    le = g[:, :, 0] + 256 * g[:, :, 1]
    rng = np.random.default_rng(1)
    rows = []
    for cx, cy in zip(rng.integers(0, w, 4000), rng.integers(0, h, 4000)):
        if le[cx, cy] == 256 and g[cx, cy, 2] == 0:
            continue
        zs = [t.height_at((cx + fx) * GRID_CELL[1], (cy + fy) * GRID_CELL[1]) for fx in (0.1, 0.5, 0.9) for fy in (0.1, 0.5, 0.9)]
        zs = [z for z in zs if z is not None]
        if zs:
            rows.append((le[cx, cy], max(zs), min(zs), g[cx, cy].tolist()))
    a = np.array([(r[0], r[1], r[2]) for r in rows], float)
    print("n", len(a), "corr LE~maxz", np.corrcoef(a[:, 0], a[:, 1])[0, 1].round(3), "LE~minz", np.corrcoef(a[:, 0], a[:, 2])[0, 1].round(3))
    A = np.vstack([a[:, 1], np.ones(len(a))]).T
    coef = np.linalg.lstsq(A, a[:, 0], rcond=None)[0]
    print("LE = %.5f * maxz + %.1f" % tuple(coef), " -> map units per LE step %.1f" % (1 / coef[0]))
    for r in rows[:12]:
        print(r)
main()
