import pickle, math
from collections import Counter, defaultdict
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
    # zones in the depot frame (m): slab (-27..32, -28..28), stub (-3..7, -42..-28), ring outside
    def zone(lx, ly):
        lx, ly = lx/260, ly/260
        if -27 <= lx <= 32 and -28 <= ly <= 28: return "slab"
        if -6 <= lx <= 9 and -46 <= ly < -28: return "stub"
        return "ring"
    area = {"slab": 59*56, "stub": 15*18}
    per = defaultdict(Counter); typ = defaultdict(Counter); depots_with = defaultdict(set)
    for it, objs in near.items():
        for name, dist, lx, ly, turn, size, mask, dz in objs:
            z = zone(lx, ly)
            d = descs.get(name); g = d.group if d else "?"
            cat = (d.category if d else "?")
            if g == "vegetation" and cat.endswith("Arbres"): g = "tree"
            per[z][g] += 1; typ[z][name.split('/')[-1]] += 1
            if z == "slab": depots_with[g].add(it)
    ring_area = math.pi*60*60 - area["slab"] - area["stub"]
    area["ring"] = ring_area
    n = len(near)
    for z in ("slab", "stub", "ring"):
        print(f"{z}: per depot per 1000 m2:", {g: round(c / n / area[z] * 1000, 1) for g, c in per[z].most_common()})
    print("depots with something in the slab:", {g: len(s) for g, s in depots_with.items()})
    print("slab top types:", typ["slab"].most_common(25))
    print("stub top types:", typ["stub"].most_common(15))
