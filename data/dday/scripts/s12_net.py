import math, json
import os
from pathlib import Path
import numpy as np
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.roadnet import RoadNet
from rusemod.cover import member
from ruse_mod_engine import sdb
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    with Edat.open(str(find_pack(GAME, "DataMap_Win.dat"))) as arc:
        names = [member("M04_Cotentin")]
        print(names)
        win = bytes(arc.read(arc.find(names[0])))
    head, bufs, tail = sdb.split_mapinfo(win)
    net = RoadNet.read(bufs[0])
    P = np.array(net.points)
    L = sum(math.dist(net.points[a], net.points[b]) for a, b, _c in net.links)
    print(f"D-Day road network: {len(P)} points, {len(net.links)} links, {L/260000:.1f} game km")
    deg = np.zeros(len(P), int)
    for a, b, _ in net.links: deg[a] += 1; deg[b] += 1
    dd, ends = [], 0
    for d in deps:
        dist = np.hypot(P[:,0]-d["x"], P[:,1]-d["y"]); k = int(np.argmin(dist))
        dd.append(dist[k]/260); ends += deg[k] == 1
    print("depot to nearest road-network point (m): min %.0f median %.0f max %.0f; nearest is a dead end for %d" % (min(dd), np.median(dd), max(dd), ends))
