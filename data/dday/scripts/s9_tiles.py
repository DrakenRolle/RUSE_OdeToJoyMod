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
def bez(p, n=16):
    x0,y0,x1,y1,x2,y2,x3,y3 = p
    t = np.linspace(0,1,n)[:,None]
    return ((1-t)**3)*np.array([[x0,y0]]) + 3*((1-t)**2)*t*np.array([[x1,y1]]) + 3*(1-t)*t*t*np.array([[x2,y2]]) + t**3*np.array([[x3,y3]])
if __name__ == "__main__":
    with Edat.open(str(find_pack(GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    sc = Scenery(raw); names = sc.names
    rs = set(road_stickers(names, descs))
    # distinct placements per block (by world origin)
    places = defaultdict(set)
    todo = [(r, IDENTITY) for r in sc.roots()]
    objs = []   # (x, y, sym, block)
    while todo:
        i, m = todo.pop()
        key = (round(m[3]), round(m[7]), round(m[0], 3), round(m[4], 3))
        if key in places[i]:
            continue          # the same placement reached twice (far + full listing)
        places[i].add(key)
        for it in sc.blocks[i].items:
            if it.kind == "object":
                mm = compose(m, it.matrix()); objs.append((mm[3], mm[7], it.symbol, i))
            elif it.kind == "child":
                todo.append((sc._by_offset[it.child_offset], compose(m, it.matrix())))
    n_pl = {i: len(s) for i, s in places.items()}
    xs = np.array([o[0] for o in objs]); ys = np.array([o[1] for o in objs]); sy = np.array([o[2] for o in objs]); bl = np.array([o[3] for o in objs])
    print("objects (distinct placements):", len(objs))
    many = np.array([n_pl[b] for b in bl])
    roads = sc.roads()
    L = np.array([math.hypot(p[6]-p[0], p[7]-p[1]) for p in roads])
    print("close road pieces total: %.1f game km (pieces < 20000 units), all pieces %.1f km" % (L[L<20000].sum()/260000, L.sum()/260000))
    pts = np.concatenate([bez(p) for p, l in zip(roads, L) if l < 20000])
    d, _ = cKDTree(pts).query(np.c_[xs, ys], distance_upper_bound=20*260)
    isroad = np.array([names[s] in rs for s in sy])
    grp = np.array([(descs[names[s]].group if names[s] in descs else "?") for s in sy])
    for lab, sel in (("placed once", many == 1), ("in tiles placed 2-9x", (many > 1) & (many < 10)), ("in tiles placed >=10x", many >= 10)):
        print(f"{lab}: {sel.sum():,} objects; road stickers {np.sum(sel & isroad):,}; non-road objects within 3 m of a road: {np.sum(sel & ~isroad & (d < 780)):,}, at 10-20 m: {np.sum(sel & ~isroad & (d >= 2600) & (d < 5200)):,}")
    big = Counter(n_pl[b] for b in set(bl.tolist()))
    print("blocks by distinct placements:", sorted(big.items())[:30])
