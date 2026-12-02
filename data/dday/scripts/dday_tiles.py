"""D-Day's scenery structure: blocks, how often each is placed, tile blocks (size, count, turns), layers, LOD masks."""
import collections
import math
import pickle
import struct
import sys
import time
import os
from pathlib import Path

OUT = Path(__file__).parent


def load():
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.scenery import MEMBER, Scenery, descriptors
    from _game import game_dir   # $RUSE_GAME_DIR, else found through Steam
    game = game_dir()
    with Edat.open(str(find_pack(game, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    with Edat.open(str(find_pack(game, "DataMapM04_Cotentin_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    return raw, descs


def main():
    from rusemod.scenery import Scenery, copy_layers, compose, IDENTITY
    t0 = time.time()
    raw, descs = load()
    (OUT / "dday_scenery.bin").write_bytes(raw)
    pickle.dump(descs, open(OUT / "descs.pkl", "wb"))
    sc = Scenery(raw)
    print(f"file {len(raw):,} bytes, data {sc.fields[3]:,}, blocks {len(sc.blocks):,}, names {len(sc.names)}, "
          f"read {time.time()-t0:.1f}s")
    print("grid dims", sc.grid_dims, "grids", sc.grids)
    roots = sc.roots()
    print("roots", roots[:10], len(roots))
    weight, where = sc.placings()
    counts = sc.counts()
    layers = copy_layers(sc.names, descs)
    layer_of = {}
    for g, syms in layers.items():
        for s in syms:
            layer_of[s] = g
    for i, n in enumerate(sc.names):
        d = descs.get(n)
        if d is not None and d.group == "building":
            layer_of[i] = "building"
        elif d is not None and d.group == "decal" and i not in layer_of:
            layer_of[i] = "roadsticker"
    # hedge-like names
    # per block: own objects by layer
    own_layers = []
    for b in sc.blocks:
        c = collections.Counter()
        for it in b.items:
            if it.kind == "object":
                c[layer_of.get(it.symbol, "other")] += 1
        own_layers.append(c)
    # total by layer (whole subtree) computed bottom-up
    tot = [None] * len(sc.blocks)
    for b in reversed(sc.blocks):
        c = collections.Counter(own_layers[b.index])
        for it in b.items:
            if it.kind == "child":
                c.update(tot[sc._by_offset[it.child_offset]])
        tot[b.index] = c
    print("whole map by layer:", dict(tot[roots[0]]) if len(roots) == 1 else [dict(tot[r]) for r in roots])
    # depth of each block
    depth = [None] * len(sc.blocks)
    for r in roots:
        depth[r] = 0
    for b in sc.blocks:
        for it in b.items:
            if it.kind == "child":
                j = sc._by_offset[it.child_offset]
                depth[j] = max(depth[j] or 0, (depth[b.index] or 0) + 1)
    # histogram of weight
    hist = collections.Counter()
    for w in weight:
        hist[min(w, 1000) if w < 10 else (10 if w < 30 else 30 if w < 100 else 100 if w < 1000 else 1000)] += 1
    print("blocks by how often placed:", sorted(hist.items()))
    # block size stats
    rows = []
    for b in sc.blocks:
        x0, y0, x1, y1 = b.bbox
        rows.append((b.index, weight[b.index], counts[b.index], len(b.raw), (x1 - x0) / 260, (y1 - y0) / 260,
                     depth[b.index], sum(1 for it in b.items if it.kind == "child"),
                     sum(1 for it in b.items if it.kind == "object"), b.mask, dict(tot[b.index])))
    pickle.dump({"rows": rows, "weight": weight}, open(OUT / "blocks.pkl", "wb"))
    # the multiply-placed blocks: by depth
    by_depth = collections.defaultdict(list)
    for r in rows:
        by_depth[r[6]].append(r)
    for d in sorted(by_depth):
        rs = by_depth[d]
        multi = [r for r in rs if r[1] > 1]
        print(f"depth {d}: {len(rs)} blocks, {len(multi)} placed >1; bytes {sum(r[3] for r in rs):,}; "
              f"objects stored {sum(r[8] for r in rs):,}")
    # biggest bytes
    print("\nTop multi-placed blocks by weight*objects:")
    multi = sorted([r for r in rows if r[1] > 1], key=lambda r: -r[1] * r[2])
    for r in multi[:40]:
        print(f"  blk {r[0]:5d} w={r[1]:4d} objs={r[2]:6d} bytes={r[3]:8,} box={r[4]:.0f}x{r[5]:.0f} m depth={r[6]} "
              f"children={r[7]} own={r[8]} mask={r[9]:02x} {r[10]}")
    # who places the multi blocks: placements, turns
    places = collections.defaultdict(list)
    todo = [(r, IDENTITY) for r in roots]
    while todo:
        i, m = todo.pop()
        for it in sc.blocks[i].items:
            if it.kind == "child":
                j = sc._by_offset[it.child_offset]
                w = compose(m, it.matrix())
                if weight[j] > 1:
                    places[j].append((i, it.tier, w))
                todo.append((j, w))
    pickle.dump({j: [(p, t, w) for p, t, w in v] for j, v in places.items()}, open(OUT / "places.pkl", "wb"))
    print("\nplacements of the top multi blocks:")
    for r in multi[:25]:
        j = r[0]
        pl = places[j]
        turns = collections.Counter()
        mir = 0
        scales = set()
        for _p, _t, w in pl:
            a = math.degrees(math.atan2(w[4], w[0])) % 360
            turns[round(a)] += 1
            if w[0] * w[5] - w[1] * w[4] < 0:
                mir += 1
            scales.add(round(math.hypot(w[0], w[4]), 3))
        parents = collections.Counter(p for p, _t, _w in pl)
        print(f"  blk {j}: {len(pl)} places, parents {dict(parents.most_common(4))}, turns {dict(turns.most_common(8))}, "
              f"mirrored {mir}, scales {sorted(scales)[:5]}")
    print(f"done {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
