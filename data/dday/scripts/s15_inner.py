import pickle
from collections import Counter
import os
from pathlib import Path
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import descriptors
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
if __name__ == "__main__":
    near = pickle.load(open(OUT / "near.pkl", "rb"))
    with Edat.open(str(find_pack(GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    def kind(n):
        d = descs.get(n)
        if not d: return "?"
        if d.group == "vegetation": return "tree" if d.category.endswith("Arbres") else "plant"
        if d.group == "prop" and "Murets" in d.category: return "fence/wall"
        return d.group
    bands = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60)]
    import math
    for lo, hi in bands:
        c = Counter(); deps = Counter()
        for it, objs in near.items():
            seen = set()
            for name, dist, lx, ly, *_ in objs:
                if lo * 260 <= dist < hi * 260:
                    k = kind(name); c[k] += 1; seen.add(k)
            deps.update(seen)
        area = math.pi * (hi * hi - lo * lo) / 1000.0
        print(f"{lo:2d}-{hi:2d} m: per depot per 1000 m2 " + ", ".join(f"{k} {v/len(near)/area:.1f} ({deps[k]} depots)" for k, v in c.most_common()))
