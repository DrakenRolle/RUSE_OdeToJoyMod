import math
from collections import Counter
import os
from pathlib import Path
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.buildinglook import SYMBOL_FILES, symbols, _layout
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
if __name__ == "__main__":
    with Edat.open(str(find_pack(GAME, "DataMap_Win.dat"))) as arc:
        raw = bytes(arc.read(arc.find(SYMBOL_FILES[0])))
    syms = symbols(raw)
    sc, f, table, names2 = _layout(raw)
    for s in ['Ger_DalleDepot', 'Ger_DalleDepot_NEW', 'ger_dalledepot2', 'ger_dalledepot3', 'depot_fake', 'FR_batiment_depot', 'US_batimentdepot']:
        root = sc.block_at(syms[s])
        xs, ys, c = [], [], Counter()
        for sym, m in sc.walk(root.index):
            c[sc.names[sym].replace('TypeWarrior/', '')] += 1; xs.append(m[3]); ys.append(m[7])
        bx = root.bbox
        print(f"== {s}: box {(bx[2]-bx[0])/260:.0f} x {(bx[3]-bx[1])/260:.0f} m; objects span x {min(xs)/260:.0f}..{max(xs)/260:.0f} y {min(ys)/260:.0f}..{max(ys)/260:.0f} m")
        print("   ", dict(c.most_common(25)))
