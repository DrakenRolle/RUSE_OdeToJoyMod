"""Is D-Day's picture blended across hex edges? Deviation between placements of one tile, by distance to the edge."""
import collections, math, pickle
import os
from pathlib import Path
import numpy as np
OUT = Path(__file__).parent
A = 226.8310172617747 * 260
def main():
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.groundpaint import _picture_sampler, map_bounds
    from rusemod.tmst import Tmst
    from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
    arc = Edat.open(str(find_pack(game_dir(), "DataMapM04_Cotentin_v09.dat")))
    rd = lambda m: bytes(arc.read(arc.find(m)))
    at = _picture_sampler(Tmst(rd("output\highdef.tmst_pc"), rd("output\highdef.tmst_chunk_pc")), map_bounds(rd("output\highdef.tms")), 0)
    big = pickle.load(open(OUT / "big.pkl", "rb"))
    by = collections.defaultdict(list)
    for p in big:
        by[p[0]].append(p)
    rng = np.random.default_rng(5)
    loc = np.column_stack([rng.uniform(-135, 135, 3000), rng.uniform(-125, 125, 3000)]) * 260
    normals = np.array([(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (30, 90, 150, 210, 270, 330)])
    edge_m = (A / 2 - (loc @ normals.T).max(1)) / 260      # >0 inside the hex, <0 outside
    bins = [(-25, -10), (-10, 0), (0, 5), (5, 10), (10, 20), (20, 40), (40, 120)]
    acc = collections.defaultdict(list)
    for j in (108, 69, 37, 72, 96, 73, 116, 84, 117, 125):
        P = []
        for p in by[j][:16]:
            c, s = math.cos(math.radians(p[3])), math.sin(math.radians(p[3]))
            P.append([at(p[1] + c * u - s * w, p[2] + s * u + c * w) or (np.nan,) * 3 for u, w in loc])
        P = np.array(P, float)
        dev = np.nanmean(np.abs(P - np.nanmedian(P, 0)), (0, 2))
        for lo, hi in bins:
            sel = (edge_m >= lo) & (edge_m < hi)
            acc[(lo, hi)].append(np.nanmean(dev[sel]))
    for b in bins:
        print(f"distance to hex edge {b[0]:>4}..{b[1]:>4} m: mean |RGB - tile median| = {np.mean(acc[b]):.1f}")
main()
