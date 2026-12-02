"""The top block's children: where they sit (a hex lattice?), turns, local origin vs bbox, what each holds."""
import collections
import math
import pickle
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent


def main():
    from rusemod.scenery import Scenery, compose, IDENTITY
    raw = (OUT / "dday_scenery.bin").read_bytes()
    sc = Scenery(raw)
    blocks = pickle.load(open(OUT / "blocks.pkl", "rb"))
    rows = {r[0]: r for r in blocks["rows"]}
    weight = blocks["weight"]
    top = sc.blocks[0]
    print("top bbox m", [round(v / 260) for v in top.bbox], "items", len(top.items),
          "objects", sum(it.kind == "object" for it in top.items), "children", sum(it.kind == "child" for it in top.items),
          "roads", sum(it.kind == "road" for it in top.items))
    kids = []
    for it in top.items:
        if it.kind == "child":
            j = sc._by_offset[it.child_offset]
            m = it.matrix()
            kids.append((j, m, it.tier, it.word))
    print("children of top:", len(kids), "distinct", len({k[0] for k in kids}))
    # per child: translation, turn, bbox centre in local coords
    pts = []
    for j, m, tier, w in kids:
        b = sc.blocks[j]
        x0, y0, x1, y1 = b.bbox
        cxl, cyl = (x0 + x1) / 2, (y0 + y1) / 2
        turn = math.degrees(math.atan2(m[4], m[0])) % 360
        pts.append((j, m[3], m[7], turn, cxl, cyl, m[11], (x1 - x0), (y1 - y0)))
    pts.sort(key=lambda p: (p[2], p[1]))
    # local centres
    print("local bbox centres (m) of a few:", [(p[0], round(p[4] / 260), round(p[5] / 260)) for p in pts[:10]])
    print("z of placements:", sorted({round(p[6]) for p in pts})[:10])
    xy = np.array([(p[1], p[2]) for p in pts]) / 260.0
    # nearest-neighbour distances
    from scipy.spatial import cKDTree
    t = cKDTree(xy)
    d, idx = t.query(xy, k=7)
    print("NN distances m:", np.round(np.percentile(d[:, 1], [5, 25, 50, 75, 95]), 1))
    print("6th NN distances m:", np.round(np.percentile(d[:, 6], [5, 25, 50, 75, 95]), 1))
    # neighbour direction angles
    angs = []
    for i in range(len(xy)):
        for k in range(1, 7):
            if d[i, k] < 300:
                v = xy[idx[i, k]] - xy[i]
                angs.append(round(math.degrees(math.atan2(v[1], v[0])) % 180))
    print("neighbour directions (deg, mod 180):", collections.Counter(angs).most_common(12))
    # is it a lattice? fit basis
    # print x,y sorted unique rounded
    xs = sorted({round(p[1] / 260, 1) for p in pts})
    ys = sorted({round(p[2] / 260, 1) for p in pts})
    print("distinct x:", len(xs), xs[:20])
    print("distinct y:", len(ys), ys[:20])
    # tile grid: placements with turn not multiple of 60?
    tc = collections.Counter(round(p[3], 1) for p in pts)
    print("turns:", tc.most_common(20))
    # child sizes
    print("child box sizes m:", collections.Counter((round(p[7] / 2600) * 10, round(p[8] / 2600) * 10) for p in pts).most_common(15))
    # distinct blocks and their counts as top children
    c = collections.Counter(p[0] for p in pts)
    print("top child blocks and count:", sorted(c.items(), key=lambda kv: -kv[1]))
    # tiles per tile kind: weight etc
    pickle.dump(pts, open(OUT / "top_children.pkl", "wb"))
    # map extent covered
    print("x range m", xy[:, 0].min(), xy[:, 0].max(), "y range", xy[:, 1].min(), xy[:, 1].max())


if __name__ == "__main__":
    main()
