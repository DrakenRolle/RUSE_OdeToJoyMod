"""The big landscape tiles: are they on a hex lattice? What do the small top children hold?"""
import collections
import math
import pickle
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent


def main():
    from rusemod.scenery import Scenery
    sc = Scenery((OUT / "dday_scenery.bin").read_bytes())
    pts = pickle.load(open(OUT / "top_children.pkl", "rb"))
    blocks = pickle.load(open(OUT / "blocks.pkl", "rb"))
    rows = {r[0]: r for r in blocks["rows"]}
    big = [p for p in pts if p[7] > 200 * 260 and p[8] > 200 * 260]
    small = [p for p in pts if not (p[7] > 200 * 260 and p[8] > 200 * 260)]
    print("big tiles placed:", len(big), "distinct:", len({p[0] for p in big}))
    # local bbox centre of the big tiles
    print("big local centres m:", collections.Counter((round(p[4] / 2600) * 10, round(p[5] / 2600) * 10) for p in big).most_common(8))
    turns = collections.Counter(round(p[3]) % 360 for p in big)
    print("big turns:", turns.most_common(12))
    xy = np.array([(p[1], p[2]) for p in big]) / 260.0
    from scipy.spatial import cKDTree
    t = cKDTree(xy)
    d, idx = t.query(xy, k=7)
    print("big NN m:", np.round(np.percentile(d[:, 1], [1, 5, 25, 50, 75, 95]), 2))
    print("big 6th NN m:", np.round(np.percentile(d[:, 6], [5, 25, 50, 75, 95]), 2))
    angs = collections.Counter()
    for i in range(len(xy)):
        for k in range(1, 7):
            if d[i, k] < 300:
                v = xy[idx[i, k]] - xy[i]
                angs[round(math.degrees(math.atan2(v[1], v[0])) % 180, 1)] += 1
    print("big neighbour dirs:", angs.most_common(10))
    # lattice fit: hex with spacing a: rows along x? test a = median NN
    a = float(np.median(d[:, 1]))
    print("spacing a =", a)
    # find origin: residual mod lattice using basis e1=(a,0), e2=(a/2, a*sqrt3/2) or rotated by 30
    for name, e1, e2 in (("flat rows (x)", (a, 0), (a / 2, a * math.sqrt(3) / 2)),
                         ("cols (y)", (0, a), (a * math.sqrt(3) / 2, a / 2))):
        B = np.array([e1, e2]).T
        inv = np.linalg.inv(B)
        uv = (inv @ (xy - xy[0]).T).T
        res = uv - np.round(uv)
        err = np.hypot(*(B @ res.T))
        print(f"  {name}: residual m p50 {np.median(err):.2f} p95 {np.percentile(err, 95):.2f} max {err.max():.2f}")
    print("first big tile at m", xy[0], "block", big[0][0])
    # extents: the bboxes of tiles in local coords
    for j in sorted({p[0] for p in big}, key=lambda j: -sum(1 for p in big if p[0] == j))[:12]:
        b = sc.blocks[j]
        x0, y0, x1, y1 = (v / 260 for v in b.bbox)
        print(f"  tile {j}: placed {sum(1 for p in big if p[0] == j)} as top child, weight {blocks['weight'][j]}, local box "
              f"x {x0:.0f}..{x1:.0f} y {y0:.0f}..{y1:.0f}; holds {rows[j][10]}")
    # small top children: what are they
    sc_count = collections.Counter(p[0] for p in small)
    print("\nsmall top children:")
    for j, n in sc_count.most_common(12):
        r = rows[j]
        b = sc.blocks[j]
        names = collections.Counter(sc.names[it.symbol].split('/')[-1] for it in b.items if it.kind == 'object')
        print(f"  blk {j}: {n} as top child, box {r[4]:.0f}x{r[5]:.0f} m, holds {r[10]}, own names {names.most_common(6)}")
    pickle.dump(big, open(OUT / "big.pkl", "wb"))


if __name__ == "__main__":
    main()
