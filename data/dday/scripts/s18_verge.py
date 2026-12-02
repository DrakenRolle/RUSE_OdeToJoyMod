import math
from collections import Counter
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import MEMBER, Scenery, descriptors, walk_levels, road_stickers
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
def bez(p, n=6):
    x0,y0,x1,y1,x2,y2,x3,y3 = p
    t = np.linspace(0,1,n)[:,None]
    return ((1-t)**3)*np.array([[x0,y0]]) + 3*((1-t)**2)*t*np.array([[x1,y1]]) + 3*(1-t)*t*t*np.array([[x2,y2]]) + t**3*np.array([[x3,y3]])
if __name__ == "__main__":
    with Edat.open(str(find_pack(GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    sc = Scenery(raw); names = sc.names
    roads = [p for p in sc.roads() if math.hypot(p[6]-p[0], p[7]-p[1]) < 20000]
    pts = np.concatenate([bez(p) for p in roads]); tree = cKDTree(pts)
    bsy = {i for i, n in enumerate(names) if n in descs and descs[n].group == "building"}
    B = np.array([[m[3], m[7]] for s, m, _k in walk_levels(sc, (-1e9,-1e9,1e9,1e9), bsy)])
    btree = cKDTree(B)
    H = 25 * 260
    found = []
    for x, y in pts[::7]:
        idx = tree.query_ball_point((x, y), H * 1.6)
        Q = pts[idx]
        for axis in (0, 1):
            along = Q[:, axis] - (x if axis == 0 else y)
            across = Q[:, 1 - axis] - (y if axis == 0 else x)
            inside = (np.abs(along) <= H) & (np.abs(across) <= H)
            mine = inside & (np.abs(across) <= 2.0 * 260)
            if mine.sum() < 4 or np.ptp(along[mine]) < 1.8 * H: continue   # the road runs the whole square, straight
            if (inside & ~mine).any(): continue                           # no other road in it
            if btree.query_ball_point((x, y), 40 * 260): continue
            found.append((round(x), round(y), "E-W" if axis == 0 else "N-S"))
    # thin out (at least 150 m apart)
    keep = []
    for f in found:
        if all(math.hypot(f[0]-k[0], f[1]-k[1]) > 150*260 for k in keep): keep.append(f)
    print(len(found), "candidate squares; spread out:", len(keep))
    allsy = set(range(len(names))); rs = set(road_stickers(names, descs))
    for x, y, ax in keep[:8]:
        c = Counter()
        for s, m, _k in walk_levels(sc, (x-H, y-H, x+H, y+H), allsy):
            n = names[s]; d = descs.get(n)
            if n in rs: c["road sticker"] += 1
            elif d: c["tree" if d.category.endswith("Arbres") else d.group] += 1
        print(f"  sx = {x}, sy = {y} ({ax} road): {dict(c)}")
