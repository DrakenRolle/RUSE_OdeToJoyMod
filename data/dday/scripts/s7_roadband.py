import math
from collections import Counter, defaultdict
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import MEMBER, Scenery, descriptors, compose, IDENTITY, road_stickers
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
def bez(p, n=16):
    x0,y0,x1,y1,x2,y2,x3,y3 = p
    t = np.linspace(0,1,n)[:,None]
    return ((1-t)**3)*np.array([[x0,y0]]) + 3*((1-t)**2)*t*np.array([[x1,y1]]) + 3*(1-t)*t*t*np.array([[x2,y2]]) + t**3*np.array([[x3,y3]])
if __name__ == "__main__":
    with Edat.open(str(find_pack(GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    sc = Scenery(raw)
    names = sc.names
    weight, _ = sc.placings()
    roads = sc.roads()
    # keep only close pieces (short), the far-view long pieces repeat them
    L = [math.hypot(p[6]-p[0], p[7]-p[1]) for p in roads]
    print("road pieces:", len(roads), "length median %.0f, total %.1f km (game)" % (np.median(L), sum(L)/260/1000))
    pts = np.concatenate([bez(p) for p, l in zip(roads, L) if l < 20000])
    tree = cKDTree(pts)
    rs = set(road_stickers(names, descs))
    def layer(n):
        d = descs.get(n)
        if d is None: return "?"
        if n in rs: return "road-sticker"
        if d.group == "vegetation": return "tree" if d.category.endswith("Arbres") else "plant"
        return d.group
    lay = [layer(n) for n in names]
    # walk with block index
    xs, ys, sy, bw = [], [], [], []
    todo = [(r, IDENTITY) for r in sc.roots()]
    while todo:
        i, m = todo.pop()
        for it in sc.blocks[i].items:
            if it.kind == "object":
                mm = compose(m, it.matrix())
                xs.append(mm[3]); ys.append(mm[7]); sy.append(it.symbol); bw.append(weight[i])
            elif it.kind == "child":
                todo.append((sc._by_offset[it.child_offset], compose(m, it.matrix())))
    xs, ys, sy, bw = map(np.array, (xs, ys, sy, bw))
    print("objects placed:", len(xs))
    d, _ = tree.query(np.c_[xs, ys], distance_upper_bound=20*260)
    lay_a = np.array(lay)[sy]
    for lim in (3, 6, 10):
        sel = d < lim*260
        c = Counter(zip(lay_a[sel], bw[sel] > 1))
        print(f"within {lim} m of a road centreline:", {f"{k[0]}{'(tiled)' if k[1] else '(once)'}": v for k, v in sorted(c.items())})
    # density comparison: band 0-3 m vs 10-20 m, per layer, per km of road
    band = (d < 3*260); ring = (d >= 10*260) & (d < 20*260)
    for L_ in ("tree", "plant", "prop", "decal", "building"):
        a = np.sum(band & (lay_a == L_)) / 6.0; b = np.sum(ring & (lay_a == L_)) / 20.0
        print(f"  {L_}: per metre of band width: on the road (0-3 m) {a:,.0f}, beside it (10-20 m) {b:,.0f}")
    # blocks placed many times: how many of their placements overlap a road band at all
    tiled = bw > 1
    print("tiled objects:", tiled.sum(), "of which within 3 m of a road:", (tiled & band).sum())
