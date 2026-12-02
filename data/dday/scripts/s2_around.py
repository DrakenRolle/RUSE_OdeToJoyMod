import math, json, pickle
from collections import Counter, defaultdict
import os
from pathlib import Path
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import MEMBER, Scenery, descriptors, walk_levels
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
OUT = Path(__file__).parent
R = 60 * 260.0
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    with Edat.open(str(find_pack(GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    sc = Scenery(raw)
    names = sc.names
    allsyms = set(range(len(names)))
    near = {}
    for d in deps:
        box = (d["x"] - R, d["y"] - R, d["x"] + R, d["y"] + R)
        objs = []
        c, s = math.cos(-d["rot"]), math.sin(-d["rot"])
        for sym, m, mask in walk_levels(sc, box, allsyms):
            dx, dy = m[3] - d["x"], m[7] - d["y"]
            dist = math.hypot(dx, dy)
            if dist > R:
                continue
            lx, ly = c * dx - s * dy, s * dx + c * dy
            size = math.hypot(m[0], m[4])
            turn = math.degrees(math.atan2(m[4], m[0]))
            objs.append((names[sym], round(dist), round(lx), round(ly), round(turn - math.degrees(d["rot"]), 1), round(size, 3), int(mask) & 31, round(m[11]-d["z"])))
        near[d["item"]] = objs
    pickle.dump(near, open(OUT / "near.pkl", "wb"))
    # per-type: how many depots have it within 15 m / 30 m / 60 m
    for lim in (8 * 260, 15 * 260, 30 * 260, 60 * 260):
        cnt = Counter()
        tot = Counter()
        for it, objs in near.items():
            seen = set()
            for o in objs:
                if o[1] <= lim:
                    seen.add(o[0]); tot[o[0]] += 1
            cnt.update(seen)
        print(f"--- within {lim/260:.0f} m: types near >= 25% of the {len(deps)} depots")
        for t, n in cnt.most_common():
            if n < len(deps) * 0.25:
                break
            dsc = descs.get(t)
            print(f"  {n:3d} depots, {tot[t]:5d} objs  {t}  [{dsc.group if dsc else '?'} / {dsc.category if dsc else '?'}]")
