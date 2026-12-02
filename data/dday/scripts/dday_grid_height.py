"""Are a scenery grid record's bytes 0-1 the cell's ground height (or its objects' top)?"""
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
    game = game_dir()
    arc = Edat.open(str(find_pack(game, "DataMapM04_Cotentin_v09.dat")))
    t = Tms(bytes(arc.read(arc.find("output\\highdef.tms"))))
    sc = Scenery((OUT / "dday_scenery.bin").read_bytes())
    rng = np.random.default_rng(0)
    for level in (1, 2):
        w, h = sc.grid_dims[2 * level], sc.grid_dims[2 * level + 1]
        r = GRID_RECORD[level]
        off, n = sc.grids[level]
        g = np.frombuffer(sc.raw[off:off + n], np.uint8).reshape(w, h, r).astype(np.int64)
        le = g[:, :, 0] + 256 * g[:, :, 1]
        be = 256 * g[:, :, 0] + g[:, :, 1]
        cells = [(int(a), int(b)) for a, b in zip(rng.integers(0, w, 3000), rng.integers(0, h, 3000))]
        zs, les, bes = [], [], []
        for cx, cy in cells:
            x, y = (cx + 0.5) * GRID_CELL[level], (cy + 0.5) * GRID_CELL[level]
            z = t.height_at(x, y)
            if z is None:
                continue
            zs.append(z); les.append(le[cx, cy]); bes.append(be[cx, cy])
        zs, les, bes = np.array(zs, float), np.array(les, float), np.array(bes, float)
        print(f"level {level}: n={len(zs)} ground z range {zs.min():.0f}..{zs.max():.0f}; corr(z, LE)={np.corrcoef(zs, les)[0,1]:.3f}, "
              f"corr(z, BE)={np.corrcoef(zs, bes)[0,1]:.3f}")
        sel = np.argsort(zs)[:: max(1, len(zs) // 10)]
        print("   z vs BE samples:", [(round(zs[i]), int(bes[i])) for i in sel])
        k = bes > 1
        if k.sum() > 10:
            ratio = zs[k] / bes[k]
            print(f"   z/BE p10/50/90 {np.percentile(ratio, [10, 50, 90]).round(2)}")


if __name__ == "__main__":
    main()
