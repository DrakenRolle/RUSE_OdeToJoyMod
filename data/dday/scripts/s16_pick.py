import math, json, pickle
from collections import Counter
import os
from pathlib import Path
import numpy as np
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import descriptors
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    near = pickle.load(open(OUT / "near.pkl", "rb"))
    pts = np.load(OUT / "dday_roadpts.npy")
    with Edat.open(str(find_pack(GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    rows = []
    for d in deps:
        c, s = math.cos(-d["rot"]), math.sin(-d["rot"])
        dx, dy = pts[:,0]-d["x"], pts[:,1]-d["y"]
        lx, ly = c*dx - s*dy, s*dx + c*dy
        sel = (np.abs(lx) < 60*260) & (ly < -30*260) & (ly > -75*260)   # the road band in front of the stub
        if sel.sum() < 5:
            rows.append((d["item"], None)); continue
        X, Y = lx[sel]/260, ly[sel]/260
        A = np.polyfit(X, Y, 1)          # local road as y = a x + b
        resid = np.abs(Y - np.polyval(A, X)).max()
        ang = math.degrees(math.atan(A[0]))
        objs = near[d["item"]]
        nb = sum(1 for o in objs if descs.get(o[0]) and descs[o[0]].group == "building")
        nt = sum(1 for o in objs if o[1] < 35*260 and descs.get(o[0]) and descs[o[0]].category.endswith("Arbres"))
        rows.append((d["item"], (round(ang, 1), round(A[1], 1), round(resid, 1), nb, nt, len(objs), round(d["rot"], 3), round(d["x"]), round(d["y"]))))
    print("item: (road angle to local x deg, road offset on local y m, worst deviation from straight m, buildings<60m, trees<35m, objects<60m, rot, x, y)")
    for it, r in rows: print(it, r)
    angs = [r[0] for _i, r in rows if r]
    print("road angle to the depot's local x: median %.1f, |angle|<10: %d of %d" % (np.median(angs), sum(abs(a) < 10 for a in angs), len(angs)))
