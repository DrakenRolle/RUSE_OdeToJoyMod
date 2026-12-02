import math, json
from collections import Counter
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.statedb import corners
from ruse_mod_engine import sdb
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.find("output\output.sdb")))
    p = sdb.parse(raw)
    g, R = sdb.to_grid(p)
    g = np.asarray(g).reshape(R, R)
    x0, y0, x1, y1 = corners(p)
    print("grid", R, "box", (x0, y0, x1, y1), "cell %.1f m" % ((x1 - x0) / R / 260))
    def at(x, y):
        c = int((x - x0) / (x1 - x0) * R); r = int((y - y0) / (y1 - y0) * R)
        return g[r, c] if 0 <= r < R and 0 <= c < R else None
    print("whole map values:", Counter(g[: int(2621440 / (y1-y0) * R), : int(3932160/(x1-x0)*R)].ravel().tolist()).most_common(10))
    slab = Counter(); ring = Counter()
    for d in deps:
        c, s = math.cos(d["rot"]), math.sin(d["rot"])
        for lx in np.arange(-25, 31, 3.0):
            for ly in np.arange(-28, 27, 3.0):
                slab[at(d["x"] + (c*lx - s*ly)*260, d["y"] + (s*lx + c*ly)*260)] += 1
        for a in np.linspace(0, 2*math.pi, 72, endpoint=False):
            ring[at(d["x"] + 90*260*math.cos(a), d["y"] + 90*260*math.sin(a))] += 1
    print("under depot slabs:", slab.most_common(6))
    print("90 m round depots:", ring.most_common(6))
    pts = np.load(OUT / "dday_roadpts.npy")
    cnt = Counter()
    for x, y in pts[::5]:
        cnt[at(x, y)] += 1
    print("on road centrelines:", cnt.most_common(6))
