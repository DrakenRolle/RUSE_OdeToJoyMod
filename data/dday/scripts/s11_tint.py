import math, json
import os
from pathlib import Path
import numpy as np
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.groundpaint import DETAIL, _detail_reader, grid_bounds, _tint_of
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.find(DETAIL))); mesh = bytes(arc.read(arc.find("output\highdef.tms")))
    at = _detail_reader(raw, grid_bounds(mesh))
    rng = np.random.default_rng(1)
    def sample(x, y, r0, r1, n=60):
        out = []
        for _ in range(n):
            a = rng.uniform(0, 2*math.pi); r = math.sqrt(rng.uniform(r0*r0, r1*r1))
            v = at(x + r*math.cos(a)*260, y + r*math.sin(a)*260)
            if v: out.append(_tint_of(v[0], v[1], v[3]))
        return np.array(out)
    slab = np.concatenate([sample(d["x"], d["y"], 0, 22) for d in deps])
    ring = np.concatenate([sample(d["x"], d["y"], 70, 120) for d in deps])
    print("tint (r,g,b 0-1) under the slabs: mean", slab.mean(0).round(3), "sd", slab.std(0).round(3))
    print("tint 70-120 m away:              mean", ring.mean(0).round(3), "sd", ring.std(0).round(3))
