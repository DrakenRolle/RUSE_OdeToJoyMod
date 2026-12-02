"""Does D-Day's ground picture repeat with its landscape tiles? Sample the picture at the same local points of two
placements of one tile (same turn and different turns), against a control (a tile of another kind)."""
import collections
import math
import pickle
import random
import os
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent


def main():
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.groundpaint import _picture_sampler, map_bounds, grid_bounds
    from rusemod.tmst import Tmst
    from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
    game = game_dir()
    arc = Edat.open(str(find_pack(game, "DataMapM04_Cotentin_v09.dat")))

    def rd(m):
        return bytes(arc.read(arc.find(m)))
    mesh = rd("output\\highdef.tms")
    bounds = map_bounds(mesh)
    print("highdef bounds m:", [round(v / 260, 1) for v in bounds], "grid bounds", [round(v / 260, 1) for v in grid_bounds(mesh)])
    store = Tmst(rd("output\\highdef.tmst_pc"), rd("output\\highdef.tmst_chunk_pc"))
    print("store depth", store.depth, "grid", store.grid_w, store.grid_h, "tiles", len(store.tiles))
    lv = collections.Counter(t.level for t in store.tiles)
    print("tiles per level", sorted(lv.items()))
    t0 = next(t for t in store.tiles if t.level == 0)
    from rusemod.groundpaint import _dims
    print("level-0 tile dims", _dims(store, t0))
    at = _picture_sampler(store, bounds, 0)
    big = pickle.load(open(OUT / "big.pkl", "rb"))
    by = collections.defaultdict(list)
    for p in big:
        by[p[0]].append(p)
    rng = random.Random(1)
    # local sample points within the hex (flat-to-flat 226.8 m, flat sides at y = +-113)
    pts = []
    while len(pts) < 400:
        u, v = rng.uniform(-125, 125), rng.uniform(-110, 110)
        pts.append((u * 260, v * 260))

    def sample(p):
        _j, x, y, turn = p[0], p[1], p[2], p[3]
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        out = []
        for u, v in pts:
            wx, wy = x + c * u - s * v, y + s * u + c * v
            got = at(wx, wy)
            out.append(got if got is not None else (np.nan, np.nan, np.nan))
        return np.array(out, float)

    def diff(a, b):
        return float(np.nanmean(np.abs(a - b)))
    for j in (108, 69, 37, 72, 96, 73):
        pl = by[j]
        same = collections.defaultdict(list)
        for p in pl:
            same[round(p[3]) % 360].append(p)
        sams = {id(p): sample(p) for p in pl[:20]}
        same_d, other_d = [], []
        for a in pl[:20]:
            for b in pl[:20]:
                if a is b:
                    continue
                d = diff(sams[id(a)], sams[id(b)])
                (same_d if round(a[3]) % 360 == round(b[3]) % 360 else other_d).append(d)
        # control: another tile kind
        ctrl = [diff(sams[id(pl[0])], sample(q)) for q in by[(j + 1) if (j + 1) in by else 107][:5]]
        print(f"tile {j}: mean |RGB diff| same turn {np.mean(same_d) if same_d else float('nan'):.1f} "
              f"(n={len(same_d)}, min {min(same_d) if same_d else float('nan'):.1f}), other turn {np.mean(other_d):.1f}, "
              f"control (another tile) {np.mean(ctrl):.1f}")
    # also: unturned diff — maybe the picture is drawn in map axes (not turned with the tile)
    # check whether the picture repeats with the tile but WITHOUT the tile's turn
    j = 108
    pl = by[j]
    a = pl[0]
    for b in pl[1:8]:
        a0 = sample((a[0], a[1], a[2], 0.0))
        b0 = sample((b[0], b[1], b[2], 0.0))
        bt = sample(b)
        at_ = sample(a)
        print(f"  108 pair turns {a[3]:.0f}/{b[3]:.0f}: turned-with-tile diff {diff(at_, bt):.1f}; unturned {diff(a0, b0):.1f}")


if __name__ == "__main__":
    main()
