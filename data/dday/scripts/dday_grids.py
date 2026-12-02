"""D-Day's scenery grids: what each record's bytes hold against the objects really in each cell."""
import collections
import pickle
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent


def main():
    from rusemod.scenery import Scenery, GRID_CELL, GRID_RECORD
    sc = Scenery((OUT / "dday_scenery.bin").read_bytes())
    # count objects per cell (all objects) via a walk
    xs, ys, syms = [], [], []
    for s, m in sc.walk():
        xs.append(m[3]); ys.append(m[7]); syms.append(s)
    xs, ys = np.array(xs), np.array(ys)
    print("objects walked", len(xs))
    for level in range(3):
        w, h = sc.grid_dims[2 * level], sc.grid_dims[2 * level + 1]
        r = GRID_RECORD[level]
        off, n = sc.grids[level]
        g = np.frombuffer(sc.raw[off:off + n], np.uint8).reshape(w, h, r)   # x-major
        cnt = np.zeros((w, h), np.int64)
        cx = np.clip((xs // GRID_CELL[level]).astype(int), 0, w - 1)
        cy = np.clip((ys // GRID_CELL[level]).astype(int), 0, h - 1)
        np.add.at(cnt, (cx, cy), 1)
        print(f"\nlevel {level}: {w}x{h}, record {r} bytes")
        for b in range(r):
            c = collections.Counter(g[:, :, b].ravel().tolist())
            print(f"  byte {b}: {len(c)} distinct, top {c.most_common(8)}")
        b2 = g[:, :, 2].astype(np.int64)
        m = cnt > 0
        ratio = cnt[m] / np.maximum(b2[m], 1)
        print(f"  cells with objects {m.sum()}, with byte2>0 {(b2 > 0).sum()}; objects/byte2 p10/50/90: "
              f"{np.percentile(ratio, [10, 50, 90]).round(1)}; max count {cnt.max()}")
        # byte 2 vs count: correlation
        if r > 3:
            b3 = g[:, :, 3].astype(np.int64)
            print(f"  byte3 vs count corr {np.corrcoef(b3[m], cnt[m])[0,1]:.3f}; byte2 vs count corr {np.corrcoef(b2[m], cnt[m])[0,1]:.3f}")
            if r > 4:
                b4 = g[:, :, 4].astype(np.int64)
                print(f"  byte4 vs count corr {np.corrcoef(b4[m], cnt[m])[0,1]:.3f}")
        # words: bytes 0-1 as uint16
        w01 = g[:, :, 0].astype(np.int64) + 256 * g[:, :, 1].astype(np.int64)
        print(f"  bytes0-1 as u16: distinct {len(np.unique(w01))}, top {collections.Counter(w01.ravel().tolist()).most_common(6)}")
        # sample of cells: count vs record
        idx = np.argwhere(m)[:: max(1, m.sum() // 12)][:12]
        print("  samples (count, record):", [(int(cnt[a, b]), g[a, b].tolist()) for a, b in idx])


if __name__ == "__main__":
    main()
