"""Building blocks cut from D-Day (M04_Cotentin), the map the Europe map is built on, read-only from the owned game:

- town tiles: squares of TOWN_SIDE_M of D-Day's own towns and villages, every building object in them listed about
  the square's middle (type, x, y, turn, size, LOD mask, height). D-Day builds its houses by stacking pieces (ground
  floor, storeys, roof) at one transform; listed in a [[section]] they keep that (a placed [[object]] is grounded and
  its upper pieces would sink: rusemod.build.grounded). Four kinds by how built up they are: city (Cherbourg's
  blocks), town, village, farm.
- wood tiles: the densest squares of D-Day's own woods, to be copied whole ([[section]] copy mode: trees and the
  plants under them) and placed over Europe's forests.

The result is cached in build/dday_blocks.json (it takes a minute to walk D-Day's 15 million placements).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from . import config as C

PACK = "M04_Cotentin"
TOWN_SIDE_M = 300.0
WOOD_SIDE_M = 160.0
KINDS = {          # tile kind: (least, most buildings in it, how many tiles to keep)
    "city": (220, 100000, 4),
    "town": (90, 220, 6),
    "village": (30, 90, 8),
    "farm": (6, 30, 10),
}
WOOD_TILES = 6
WOOD_TREES = (380, 650)   # trees a wood tile holds: D-Day's middling woods (its densest hold 1,000)
CACHE = C.BUILD / "dday_blocks.json"


def _read_game(pack: str = PACK):
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.scenery import MEMBER, Scenery, descriptors
    with Edat.open(str(find_pack(C.GAME, "ZZ_GladPatchableWin.dat"))) as g:
        descs = descriptors(g)
    with Edat.open(str(find_pack(C.GAME, f"DataMap{pack}_v09.dat"))) as arc:
        raw = bytes(arc.read(arc.entry(MEMBER)))
    return Scenery(raw), descs


AFRICA = "M02_Tunisie"      # the North African campaign's map: its towns for the desert (decor set "afrique")
AFRICA_KINDS = {"town": (60, 100000, 6), "village": (15, 60, 8)}
AFRICA_CACHE = C.BUILD / "africa_blocks.json"


def town_tiles(sc, descs, kinds: dict, log=print, label: str = "") -> dict:
    """Squares of TOWN_SIDE_M of a map's built-up ground, every building piece in them listed about the middle."""
    from rusemod.scenery import walk_levels
    names = sc.names
    bsyms = {i for i, n in enumerate(names) if n in descs and descs[n].group == "building" and not descs[n].bridge}
    bs = list(walk_levels(sc, (-1e9, -1e9, 1e9, 1e9), bsyms))
    side = TOWN_SIDE_M * C.M
    cells = defaultdict(list)
    for s, m, mask in bs:
        cells[(int(m[3] // side), int(m[7] // side))].append((s, m, mask))

    def spots(objs):
        return len({(round(m[3] / 26), round(m[7] / 26)) for _s, m, _k in objs})
    ranked = sorted(cells.items(), key=lambda kv: -spots(kv[1]))
    tiles = {}
    for kind, (lo, hi, keep) in kinds.items():
        got = []
        for (cx, cy), objs in ranked:
            n = spots(objs)
            if lo <= n < hi:
                mx, my = (cx + 0.5) * side, (cy + 0.5) * side
                listed = []
                for s, m, mask in objs:
                    size = math.hypot(m[0], m[4]) or 1.0
                    turn = math.degrees(math.atan2(m[4], m[0]))
                    height = abs(m[10]) if m[10] else size
                    listed.append([names[s], round(m[3] - mx, 1), round(m[7] - my, 1), round(turn, 2),
                                   round(min(max(size, 0.05), 50.0), 4), int(mask) & 31,
                                   round(min(max(height, 0.0), 50.0), 4)])
                got.append({"buildings": n, "objects": listed[:12000]})
                if len(got) == keep:
                    break
        tiles[kind] = got
        log(f"  {label}{kind}: {len(got)} tiles of {[t['buildings'] for t in got]} buildings")
    return tiles


def africa(log=print) -> dict:
    """Town tiles of the North African campaign's map, for the desert's towns (cached)."""
    if AFRICA_CACHE.exists():
        return json.loads(AFRICA_CACHE.read_text(encoding="utf-8"))
    sc, descs = _read_game(AFRICA)
    out = {"tiles": town_tiles(sc, descs, AFRICA_KINDS, log, "Africa ")}
    AFRICA_CACHE.write_text(json.dumps(out), encoding="utf-8")
    return out


def extract(log=print) -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    from rusemod.scenery import walk_levels
    sc, descs = _read_game()
    names = sc.names
    bsyms = {i for i, n in enumerate(names) if n in descs and descs[n].group == "building" and not descs[n].bridge}
    tsyms = {i for i, n in enumerate(names) if n in descs and descs[n].category.endswith("Arbres")}
    big = (-1e9, -1e9, 1e9, 1e9)
    bs = list(walk_levels(sc, big, bsyms))
    log(f"D-Day: {len(bs):,} building pieces")
    side = TOWN_SIDE_M * C.M
    cells = defaultdict(list)
    for s, m, mask in bs:
        cells[(int(m[3] // side), int(m[7] // side))].append((s, m, mask))

    def spots(objs):
        return len({(round(m[3] / 26), round(m[7] / 26)) for _s, m, _k in objs})
    ranked = sorted(cells.items(), key=lambda kv: -spots(kv[1]))
    tiles = {}
    for kind, (lo, hi, keep) in KINDS.items():
        got = []
        for (cx, cy), objs in ranked:
            n = spots(objs)
            if lo <= n < hi:
                mx, my = (cx + 0.5) * side, (cy + 0.5) * side
                listed = []
                for s, m, mask in objs:
                    size = math.hypot(m[0], m[4]) or 1.0
                    turn = math.degrees(math.atan2(m[4], m[0]))
                    height = abs(m[10]) if m[10] else size
                    listed.append([names[s], round(m[3] - mx, 1), round(m[7] - my, 1), round(turn, 2),
                                   round(min(max(size, 0.05), 50.0), 4), int(mask) & 31,
                                   round(min(max(height, 0.0), 50.0), 4)])
                got.append({"buildings": n, "objects": listed[:12000]})
                if len(got) == keep:
                    break
        tiles[kind] = got
        log(f"  {kind}: {len(got)} tiles of {[t['buildings'] for t in got]} buildings")
    # woods: tree counts on a grid, the densest squares (spread apart)
    wside = WOOD_SIDE_M * C.M
    tc = Counter()
    for k, (s, m, _mask) in enumerate(walk_levels(sc, big, tsyms)):
        tc[(int(m[3] // wside), int(m[7] // wside))] += 1
    woods = []
    for (cx, cy), n in tc.most_common():
        if not WOOD_TREES[0] <= n <= WOOD_TREES[1]:
            continue
        if all(abs(cx - w["c"][0]) > 3 or abs(cy - w["c"][1]) > 3 for w in woods):
            woods.append({"c": [cx, cy], "sx": (cx + 0.5) * wside, "sy": (cy + 0.5) * wside, "trees": n})
        if len(woods) == WOOD_TILES:
            break
    log(f"  woods: {[w['trees'] for w in woods]} trees in the {WOOD_SIDE_M:.0f} m squares kept")
    out = {"town_side": side, "wood_side": wside, "tiles": tiles, "woods": woods}
    C.BUILD.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out), encoding="utf-8")
    return out
