"""Do D-Day's roads run along the hex tiles' edges, or through them? And what's in a tile near its edge?"""
import collections
import math
import pickle
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent
A = 226.8310172617747 * 260   # hex spacing (centre to centre), map units


def main():
    from rusemod.scenery import Scenery
    sc = Scenery((OUT / "dday_scenery.bin").read_bytes())
    big = pickle.load(open(OUT / "big.pkl", "rb"))
    cen = np.array([(p[1], p[2]) for p in big])
    from scipy.spatial import cKDTree
    tree = cKDTree(cen)
    # lattice: columns along y spaced A; neighbours at 30/90/150 deg
    roads = sc.roads()
    pts = []
    for b in roads:
        P = np.array(b).reshape(4, 2)
        for t in np.linspace(0, 1, 9):
            q = ((1 - t) ** 3) * P[0] + 3 * ((1 - t) ** 2) * t * P[1] + 3 * (1 - t) * t * t * P[2] + t ** 3 * P[3]
            pts.append(q)
    pts = np.array(pts)
    print("road pieces", len(roads), "sample points", len(pts))

    def edge_dist(q):
        """distance (m) from q to its hex's boundary: R_inner - (max projection on the 6 face normals)."""
        d, i = tree.query(q, k=2)
        c = cen[i[:, 0]]
        v = q - c
        normals = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (30, 90, 150, 210, 270, 330)]
        proj = np.max(np.stack([v[:, 0] * nx + v[:, 1] * ny for nx, ny in normals], 1), 1)
        return (A / 2 - proj) / 260, d[:, 0] / 260
    ed, dc = edge_dist(pts)
    ok = dc < 140
    rng = np.random.default_rng(0)
    rnd = np.column_stack([rng.uniform(cen[:, 0].min(), cen[:, 0].max(), 20000),
                           rng.uniform(cen[:, 1].min(), cen[:, 1].max(), 20000)])
    er, dr = edge_dist(rnd)
    okr = dr < 140
    print("road points: distance to hex edge (m) p10/25/50/75:", np.percentile(ed[ok], [10, 25, 50, 75]).round(1))
    print("random pts : distance to hex edge (m) p10/25/50/75:", np.percentile(er[okr], [10, 25, 50, 75]).round(1))
    print("share of road points within 10 m of a hex edge:", (ed[ok] < 10).mean().round(3), "random:", (er[okr] < 10).mean().round(3))
    # the road stickers inside tile 108 and 69: where do they lie in the tile (distance to edge)?
    names = sc.names
    from rusemod.scenery import ROAD_STICKER
    for j in (108, 69, 37, 96):
        b = sc.blocks[j]
        locs = []
        nm = collections.Counter()
        for s, m in sc.walk(j):
            n = names[s].split("/")[-1]
            if ROAD_STICKER.search(n):
                locs.append((m[3], m[7]))
                nm[n] += 1
        if not locs:
            continue
        L = np.array(locs)
        normals = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (30, 90, 150, 210, 270, 330)]
        proj = np.max(np.stack([L[:, 0] * nx + L[:, 1] * ny for nx, ny in normals], 1), 1)
        e = (A / 2 - proj) / 260
        print(f"tile {j}: {len(L)} road stickers {nm.most_common(5)}; their distance to the tile edge m p10/50/90 "
              f"{np.percentile(e, [10, 50, 90]).round(1)}")


if __name__ == "__main__":
    main()
