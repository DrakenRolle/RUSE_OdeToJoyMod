import math, sys, tomllib
from pathlib import Path
from rusemod.scenery import road_pieces, road_decals, ROAD_DECAL_GAP
ROOT = Path(__file__).resolve().parents[3]   # the repository
if __name__ == "__main__":
    d = tomllib.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "mod" / "OdeToJoy" / "maps" / "Europa" / "roads.toml").read_text(encoding="utf-8"))
    lines = [r["points"] for r in d["road"]]
    km = sum(math.dist(a, b) for ln in lines for a, b in zip(ln, ln[1:])) / 260000
    pts = sum(len(ln) for ln in lines)
    for step in (4000, 6000, 8000, 12000):
        n = sum(len(road_pieces(ln, step)) for ln in lines)
        print(f"model step {step}: {n} pieces = {6*n/km:.0f} vertices per game km; 65,536 hold {65536/(6*n/km):.0f} km, 37,162 hold {37162/(6*n/km):.0f} km")
    nd = sum(len(road_decals(ln, "a", "b")) for ln in lines)
    print(f"v1 lines: {len(lines)} roads, {km:.0f} game km, {pts} points ({pts/km:.0f}/km); stickers {nd/km:.0f} per km")
