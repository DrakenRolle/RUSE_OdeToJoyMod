import math
import os
from pathlib import Path
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.buildinglook import SYMBOL_FILES, symbols, symbol_pieces, _layout
from rusemod.scenery import Scenery
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
if __name__ == "__main__":
    with Edat.open(str(find_pack(GAME, "DataMap_Win.dat"))) as arc:
        raw = bytes(arc.read(arc.find(SYMBOL_FILES[0])))
    syms = symbols(raw)
    hits = [s for s in syms if "epot" in s.lower() or "dalle" in s.lower() or "ravit" in s.lower() or "supply" in s.lower()]
    print(len(syms), "symbols; depot-like:", hits)
    sc, f, table, names2 = _layout(raw)
    for s in hits:
        root = sc.block_at(syms[s])
        print("==", s, "box", root.bbox)
        for sym, m in sc.walk(root.index):
            size = math.hypot(m[0], m[4]); turn = math.degrees(math.atan2(m[4], m[0]))
            print(f"   {sc.names[sym]:45s} x={m[3]/260:7.1f} m y={m[7]/260:7.1f} m z={m[11]/260:5.1f} turn={turn:6.1f} size={size:.2f}")
