import math, json
import os
from pathlib import Path
import numpy as np
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import MEMBER, Scenery
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
def bez(p, n=8):
    x0,y0,x1,y1,x2,y2,x3,y3 = p
    t = np.linspace(0,1,n)[:,None]
    a = np.array([[x0,y0]]); b=np.array([[x1,y1]]); c=np.array([[x2,y2]]); d=np.array([[x3,y3]])
    return ((1-t)**3)*a + 3*((1-t)**2)*t*b + 3*(1-t)*t*t*c + t**3*d
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    sc = Scenery(raw)
    pieces = sc.roads()
    print("road pieces", len(pieces))
    pts = np.concatenate([bez(p) for p in pieces])
    np.save(OUT / "dday_roadpts.npy", pts)
    res = []
    for d in deps:
        dx = pts[:,0]-d["x"]; dy = pts[:,1]-d["y"]
        dist = np.hypot(dx, dy); k = int(np.argmin(dist))
        ang = math.atan2(dy[k], dx[k])        # world angle to nearest road point (x east, y south)
        rel = math.degrees(ang - d["rot"]) % 360    # in depot's frame
        # road direction at nearest point
        near = (dist < dist[k] + 3000)
        res.append((d["item"], dist[k]/260, rel))
    rels = np.array([r[2] for r in res]); dists = np.array([r[1] for r in res])
    print("distance to nearest road piece (m): min %.0f median %.0f max %.0f" % (dists.min(), np.median(dists), dists.max()))
    print(sorted(np.round(dists).astype(int)))
    print("direction of the nearest road in the depot's frame (deg, 0=+x local, 90=+y local, 270=-y local):")
    print(sorted(np.round(rels).astype(int)))
    for lim in (60, 90):
        sel = dists < lim
        h = np.histogram(rels[sel], bins=8, range=(-22.5+0, 360-22.5+0))
    # bin to 4 quadrants centred at 0,90,180,270
    q = ((rels + 45) % 360 // 90).astype(int)
    print("quadrant counts (0:+x, 1:+y, 2:-x, 3:-y):", np.bincount(q, minlength=4), " (within 70 m:", np.bincount(q[dists<70], minlength=4), ")")
