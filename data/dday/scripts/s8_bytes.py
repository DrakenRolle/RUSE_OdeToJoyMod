import time
import os
from pathlib import Path
from rusemod.build import find_pack
from rusemod.edat import Edat
from rusemod.scenery import MEMBER, Scenery, add_objects, road_decals, road_pieces
from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
GAME = game_dir()
if __name__ == "__main__":
    with Edat.open(str(find_pack(GAME, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    sc = Scenery(raw)
    print("D-Day scenery file", len(raw), "bytes; block data", sc.fields[3])
    km = 5.0
    line = [(1000000.0 + i * 13000.0, 1300000.0 + (i % 2) * 300.0) for i in range(int(km * 260000 / 13000) + 1)]
    dec = road_decals(line, "TypeWarrior/Route_Bitume", "TypeWarrior/Route_Bitume_Bords", 1590.0)
    pcs = road_pieces(line)
    t = time.time()
    new, notes = add_objects(raw, dec)
    d1 = Scenery(new).fields[3] - sc.fields[3]
    print(f"{len(dec)} decals over {km} km: +{d1:,} block bytes = {d1/len(dec):.1f} B each, {d1/km/1e3:.0f} KB per game km ({time.time()-t:.0f}s)")
    t = time.time()
    new2, notes2 = add_objects(raw, pcs)
    d2 = Scenery(new2).fields[3] - sc.fields[3]
    print(f"{len(pcs)} road pieces over {km} km: +{d2:,} block bytes = {d2/max(1,len(pcs)):.1f} B each, {d2/km/1e3:.1f} KB per km ({time.time()-t:.0f}s)")
    for n in notes2[:5]: print("  ", n[:200])
