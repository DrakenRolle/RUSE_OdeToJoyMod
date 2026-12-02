"""Tile classes: picture colour, top object names, LOD masks per layer; the top block's masks for tile references;
the best source placement per tile (cleanest picture) and the lattice origin; coverage of D-Day's land by tiles."""
import collections
import json
import math
import pickle
import os
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent
A = 226.8310172617747 * 260


def main():
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.groundpaint import _picture_sampler, map_bounds
    from rusemod.scenery import Scenery, entry_masks, walk_levels, copy_layers
    from rusemod.tmst import Tmst
    from rusemod.tms import Tms
    sc = Scenery((OUT / "dday_scenery.bin").read_bytes())
    descs = pickle.load(open(OUT / "descs.pkl", "rb"))
    big = pickle.load(open(OUT / "big.pkl", "rb"))
    table = {int(k): v for k, v in json.load(open(OUT / "tile_table.json")).items()}
    from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
    game = game_dir()
    arc = Edat.open(str(find_pack(game, "DataMapM04_Cotentin_v09.dat")))
    rd = lambda m: bytes(arc.read(arc.find(m)))
    mesh = rd("output\\highdef.tms")
    bounds = map_bounds(mesh)
    at = _picture_sampler(Tmst(rd("output\\highdef.tmst_pc"), rd("output\\highdef.tmst_chunk_pc")), bounds, 0)
    # top block masks for its child references
    top = sc.blocks[0]
    em = entry_masks(top)
    per_at = collections.defaultdict(int)
    for k, a in enumerate(top.entries):
        per_at[a] |= em.get(k, 0)
    big_ids = {p[0] for p in big}
    masks = collections.Counter()
    for it in top.items:
        if it.kind == "child" and sc._by_offset[it.child_offset] in big_ids:
            masks[per_at[it.at]] += 1
    print("top block's LOD masks on its big tile references:", masks.most_common())
    # lattice origin: residue of centres mod basis
    xy = np.array([(p[1], p[2]) for p in big])
    e1, e2 = np.array([0.0, A]), np.array([A * math.sqrt(3) / 2, A / 2])
    B = np.array([e1, e2]).T
    uv = np.linalg.solve(B, xy.T).T
    frac = uv - np.round(uv)
    o = (B @ np.median(frac, 0))
    print("lattice: centres = (%.1f, %.1f) + i*(0, %.1f) + j*(%.1f, %.1f) map units" % (o[0], o[1], A, e2[0], e2[1]))
    sites = {tuple(v) for v in np.round(uv - np.median(frac, 0)).astype(int)}
    print("distinct lattice sites holding a big tile centre:", len(sites))
    # tile hex area and D-Day land: count lattice sites over land (ground above sea)
    t = Tms(mesh)
    sea = None
    # per tile: picture colour and top names, layer masks (from one placement)
    rng = np.random.default_rng(3)
    loc = [(rng.uniform(-110, 110) * 260, rng.uniform(-100, 100) * 260) for _ in range(150)]
    by = collections.defaultdict(list)
    for p in big:
        by[p[0]].append(p)
    layers = copy_layers(sc.names, descs)
    layer_of = {s: g for g, ss in layers.items() for s in ss}
    rows = {}
    for j, v in sorted(table.items(), key=lambda kv: -kv[1]["uses"]):
        if v["multi"]:
            continue
        pics = []
        for p in by[j]:
            c, s = math.cos(math.radians(p[3])), math.sin(math.radians(p[3]))
            vals = [at(p[1] + c * u - s * w, p[2] + s * u + c * w) for u, w in loc]
            pics.append(np.array([q if q is not None else (np.nan,) * 3 for q in vals], float))
        P = np.stack(pics)
        med = np.nanmedian(P, 0)
        dev = np.nanmean(np.abs(P - med), (1, 2))
        best = int(np.argmin(dev))
        mean = np.nanmean(med, 0)
        names = collections.Counter()
        lm = collections.defaultdict(collections.Counter)
        p0 = by[j][best]
        r = 150 * 260
        for s, m, mask in walk_levels(sc, (p0[1] - r, p0[2] - r, p0[1] + r, p0[2] + r), set(range(len(sc.names)))):
            if math.hypot(m[3] - p0[1], m[7] - p0[2]) < 110 * 260:
                n = sc.names[s].split("/")[-1]
                names[n] += 1
                lm[layer_of.get(s, "other")][mask] += 1
        rows[j] = {"rgb": [round(x) for x in mean], "best_place": [round(p0[1], 1), round(p0[2], 1), round(p0[3], 1)],
                   "dev_best": round(float(dev[best]), 1), "dev_median": round(float(np.median(dev)), 1),
                   "top": names.most_common(6), "masks": {g: dict(c.most_common(3)) for g, c in lm.items()}}
        print(f"{j:4d} x{v['uses']:2d} rgb {rows[j]['rgb']} edges {[e for e, _t, _n in v['edges']]} trees {v['trees']} "
              f"bld {v['buildings']} best@({p0[1]/260:.0f},{p0[2]/260:.0f} m, {p0[3]:.0f}) dev {dev[best]:.1f}/{np.median(dev):.1f} "
              f"| {', '.join(f'{n}:{c}' for n, c in names.most_common(5))}")
    json.dump(rows, open(OUT / "tile_classes.json", "w"), indent=1)
    j = 108
    print("\nLOD masks per layer in tile 108:", rows[j]["masks"] if j in rows else None)
    j = 150
    print("LOD masks per layer in tile 150:", rows[j]["masks"] if j in rows else None)


if __name__ == "__main__":
    main()
