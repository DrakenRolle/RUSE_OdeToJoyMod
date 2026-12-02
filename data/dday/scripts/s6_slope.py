import math, json
import os
from pathlib import Path
import numpy as np
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.tms import Tms
from rusemod.bridges import Ground
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        t = Tms(bytes(arc.read(arc.find("output\highdef.tms"))))
    g = Ground(t)
    print("bounds", t.bounds)
    rng, sl = [], []
    for d in deps:
        zs = []
        c, s = math.cos(d["rot"]), math.sin(d["rot"])
        for lx in np.linspace(-27, 32, 7):
            for ly in np.linspace(-31, 28, 7):
                x = d["x"] + (c*lx - s*ly)*260; y = d["y"] + (s*lx + c*ly)*260
                zs.append(g.height_at(x, y))
        zs = np.array([z for z in zs if z is not None]) / 260
        rng.append(zs.max() - zs.min())
        sl.append(math.degrees(math.atan((zs.max()-zs.min())/80)))
    print("height range over the slab (m): median %.1f, 90%% %.1f, max %.1f" % (np.median(rng), np.percentile(rng, 90), max(rng)))
    print("as slope over 80 m (deg): median %.1f max %.1f" % (np.median(sl), max(sl)))
