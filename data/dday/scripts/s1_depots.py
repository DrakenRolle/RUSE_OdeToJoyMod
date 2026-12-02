import math, sys, json
import os
from pathlib import Path
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod import scenario as S
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
if __name__ == "__main__":
    p = find_pack(GAME, "DataMap_Win.dat")
    print(p)
    with Edat.open(str(p)) as arc:
        scs = S.of_map(arc, "M04_Cotentin")
    print(list(scs))
    allout = {}
    for fn, sc in scs.items():
        deps = []
        for i, it in enumerate(sc.items):
            if it.kind == "Spawn":
                cls = str(it.values.get("PythonClassName", ""))
                if "Depot" in cls:
                    deps.append(dict(item=i, x=it.position[0], y=it.position[1], z=it.position[2], rot=it.rotation, turns=it.turns,
                                     trucks=it.values.get("ChampInteger"), camp=it.values.get("Camp"), listed=it.listed, cls=cls))
        allout[fn] = deps
        print(fn, len(deps), "depots; rotations:", sorted({round(d['rot'],4) for d in deps}))
    for d in allout.get("leveldesign_3v3_v01.scenario", []):
        print(d)
    # all item values of one depot
    sc = scs["leveldesign_3v3_v01.scenario"]
    for i, it in enumerate(sc.items):
        if it.kind == "Spawn" and "Depot" in str(it.values.get("PythonClassName", "")):
            print("values:", it.values); break
    (OUT / "dday_depots.json").write_text(json.dumps(allout, indent=1, default=str))
