"""Each big D-Day tile's own roads: which hex edges its asphalt (Route_Bitume) crosses, where along the edge; its
classes of content (trees, buildings, water?). The road edge signatures say whether the tiles join like Wang tiles."""
import collections
import json
import math
import pickle
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent
A = 226.8310172617747 * 260
NORMAL_DEG = (30, 90, 150, 210, 270, 330)


def main():
    from rusemod.scenery import Scenery
    sc = Scenery((OUT / "dday_scenery.bin").read_bytes())
    descs = pickle.load(open(OUT / "descs.pkl", "rb"))
    big = pickle.load(open(OUT / "big.pkl", "rb"))
    blocks = pickle.load(open(OUT / "blocks.pkl", "rb"))
    rows = {r[0]: r for r in blocks["rows"]}
    names = sc.names
    uses = collections.Counter(p[0] for p in big)
    out = {}
    sig_count = collections.Counter()
    normals = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in NORMAL_DEG]
    for j, n_use in uses.most_common():
        b = sc.blocks[j]
        x0, y0, x1, y1 = b.bbox
        multi = (x1 - x0) > 320 * 260 or (y1 - y0) > 300 * 260
        asphalt, tracks = [], 0
        kinds = collections.Counter()
        for s, m in sc.walk(j):
            n = names[s].split("/")[-1]
            if n.startswith("Route_Bitume"):
                asphalt.append((m[3], m[7]))
            elif n.startswith("Chemin_"):
                tracks += 1
            d = descs.get(names[s])
            if d is not None:
                c = d.category.lower()
                if "eau" in c or "water" in c or "mer" in c or "plage" in c or "sable" in n.lower() or "marais" in n.lower():
                    kinds["wet/sand"] += 1
        edges = []
        if asphalt and not multi:
            L = np.array(asphalt)
            proj = np.stack([L[:, 0] * nx + L[:, 1] * ny for nx, ny in normals], 1)
            k = np.argmax(proj, 1)
            near = proj.max(1) > A / 2 - 12 * 260      # within 12 m of the edge
            for e in range(6):
                sel = near & (k == e)
                if sel.sum() >= 2:
                    nx, ny = normals[e]
                    t = (-L[sel, 0] * ny + L[sel, 1] * nx) / 260   # position along the edge (m, 0 = midpoint)
                    edges.append((e, round(float(np.median(t)), 1), int(sel.sum())))
        sig = tuple(e for e, _t, _n in edges)
        sig_count[(len(sig), sig)] += n_use
        r = rows[j][10]
        out[j] = {"uses": n_use, "multi": multi, "box_m": [round((x1 - x0) / 260), round((y1 - y0) / 260)],
                  "asphalt": len(asphalt), "tracks": tracks, "edges": edges, "trees": r.get("trees", 0),
                  "buildings": r.get("building", 0), "plants": r.get("plants", 0), "props": r.get("props", 0),
                  "stickers": r.get("stickers", 0), "stones": r.get("stones", 0), "wet": kinds["wet/sand"],
                  "objects": sum(r.values()), "bytes_own": rows[j][3]}
    json.dump(out, open(OUT / "tile_table.json", "w"), indent=1)
    single = {j: v for j, v in out.items() if not v["multi"]}
    print(f"tiles: {len(out)} ({len(single)} single hexes, {len(out) - len(single)} multi-hex)")
    print(f"single hexes with asphalt: {sum(1 for v in single.values() if v['asphalt'])}; without: "
          f"{sum(1 for v in single.values() if not v['asphalt'])}")
    print("edge positions of asphalt crossings (m from edge midpoint):",
          collections.Counter(round(t / 5) * 5 for v in single.values() for _e, t, _n in v["edges"]).most_common(12))
    print("road edge counts per single tile:", collections.Counter(len(v["edges"]) for v in single.values()).most_common())
    print("\nper tile (uses, edges, trees, buildings, objects):")
    for j, v in sorted(out.items(), key=lambda kv: -kv[1]["uses"])[:60]:
        print(f"  {j:4d} x{v['uses']:3d} {'MULTI' if v['multi'] else 'hex  '} box {v['box_m']} asphalt {v['asphalt']:3d} "
              f"edges {[(e, t) for e, t, _n in v['edges']]} trees {v['trees']:4d} bld {v['buildings']:3d} "
              f"objs {v['objects']:6d} wet {v['wet']}")


if __name__ == "__main__":
    main()
