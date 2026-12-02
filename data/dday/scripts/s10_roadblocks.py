import math
from collections import Counter, defaultdict
import os
from pathlib import Path
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import MEMBER, Scenery, descriptors, compose, IDENTITY, road_stickers
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
if __name__ == "__main__":
    with Edat.open(str(find_pack(GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    sc = Scenery(raw); names = sc.names
    rs = {i for i, n in enumerate(names) if n in set(road_stickers(names, descs))}
    places = defaultdict(set)
    todo = [(r, IDENTITY) for r in sc.roots()]
    while todo:
        i, m = todo.pop()
        key = (round(m[3]), round(m[7]), round(m[0], 3), round(m[4], 3))
        if key in places[i]: continue
        places[i].add(key)
        for it in sc.blocks[i].items:
            if it.kind == "child":
                todo.append((sc._by_offset[it.child_offset], compose(m, it.matrix())))
    # blocks that directly hold road stickers
    rows = []
    for b in sc.blocks:
        own = [it for it in b.items if it.kind == "object"]
        r = sum(1 for it in own if it.symbol in rs)
        if r:
            c = Counter(names[it.symbol].split('/')[-1] for it in own)
            kids = sum(1 for it in b.items if it.kind == "child")
            x0, y0, x1, y1 = b.bbox
            rows.append((len(places[b.index]), r, len(own), kids, (x1-x0)/260, (y1-y0)/260, c.most_common(6)))
    rows.sort(key=lambda r: -r[0] * r[1])
    tot = sum(p * r for p, r, *_ in rows)
    print(len(rows), "blocks hold road stickers directly; road stickers placed through them:", tot)
    for p, r, n, k, w, h, c in rows[:25]:
        print(f" placed {p:4d}x  road stickers {r:4d} of {n:5d} objects, {k} children, box {w:.0f} x {h:.0f} m: {c}")
