"""D-Day's pack members (sizes), its close-up map (div_map) and tile stores' sizes."""
import os
from pathlib import Path


def main():
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.tmst import Tgv
    from rusemod.groundpaint import DETAIL, grid_bounds
    from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
    game = game_dir()
    arc = Edat.open(str(find_pack(game, "DataMapM04_Cotentin_v09.dat")))
    tot = 0
    for e in arc.entries:
        tot += e.size if hasattr(e, "size") else 0
    for e in sorted(arc.entries, key=lambda e: -getattr(e, "size", 0))[:25]:
        print(f"  {getattr(e, 'size', 0):>12,}  {e.path}")
    raw = bytes(arc.read(arc.find(DETAIL)))
    t = Tgv(raw)
    print("div_map:", t.format, t.width, t.height, "mips", len(t.mips), "bytes", len(raw))
    mesh = bytes(arc.read(arc.find("output\\highdef.tms")))
    b = grid_bounds(mesh)
    print("grid bounds m", [v / 260 for v in b], "-> m per div pixel", (b[2] - b[0]) / 260 / t.width)


if __name__ == "__main__":
    main()
