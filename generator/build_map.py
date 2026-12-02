"""LEGACY: the old v1 map (36 x 24 cells, never good in the game). The current map is build_v2.py; this file stays
because build_v2.py uses some of its helpers (BM.*).

Ode to Joy v1: generates the Europe map mod (mod/OdeToJoy) from the open data in data/raw, and builds it.

    python fetch_data.py              # once: Natural Earth, elevation tiles, ESA WorldCover overviews
    python build_map.py               # writes mod/OdeToJoy
    python build_map.py --check       # ... and runs the R.U.S.E. 2.0 build on it, writing nothing
    python build_map.py --instance D:\\Games\\RUSE-OdeToJoy   # ... and builds a playable modded copy there

Run with the project's .venv, plus scikit-image==0.26.0 (requirements.txt). Every step is the same on every run
(fixed seeds).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from europa import cities, config as C, dday, elevation, emit, geo, landcover as LC, landuse, placement
from europa import project as P, relief, roads as RD, scenery_gen, seablocks, sectors as SEC
from europa.sectors_plan import SECTORS

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


RIVER_COLOUR = "#34505e"
ROAD_COLOUR = "#857b68"
COAT_COLOUR = "#6e6650"          # under everything: shows as the sea bed through the water
ROAD_BUDGET_KM = 36000.0         # real km of road network (v2 at 1:198: ~180 game km, ~21,000 of its 65,535 points)
LAKE_MIN_KM2 = 0.010             # game km² (~100 km² real)


def resize(a: np.ndarray, rows: int, cols: int, nearest: bool = False) -> np.ndarray:
    if a.dtype == bool:
        return np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((cols, rows), Image.NEAREST)) > 127
    mode = Image.NEAREST if nearest else Image.BILINEAR
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((cols, rows), mode))


def cached(name: str, fn):
    path = C.BUILD / f"{name}.npy"
    if path.exists():
        return np.load(path)
    a = fn()
    C.BUILD.mkdir(parents=True, exist_ok=True)
    np.save(path, a)
    return a


# --- lakes ------------------------------------------------------------------------------------------------------------
def lakes(h: np.ndarray, sea: np.ndarray):
    """Lakes as water of their own level: each lake's bed cut, its shore kept above its water, one square water stroke
    over it (rusemod.brush water: the ground under `level` inside floods). A lake touching the sea is the sea's.
    Changes `h` (game metres over the sea); returns [(x, y, half side, level m)] and the lakes' mask."""
    rows, cols = h.shape
    g = geo.Grid(cols, rows)
    px_m = (C.MAP_W / C.M) / cols
    out, mask = [], np.zeros(h.shape, bool)
    feats = [f for n in ("ne_10m_lakes", "ne_10m_lakes_europe") for f in geo.load(n)]
    for f in feats:
        polys = geo.polygons(f)
        if not polys:
            continue
        m = geo.as_array(geo.fill_polygons(g, [[p[0]] for p in polys])) > 0
        n = int(m.sum())
        if n * (px_m / 1000.0) ** 2 < LAKE_MIN_KM2:
            continue
        ring = ndimage.binary_dilation(m, iterations=2) & ~m
        if (ring & sea).any() or not ring.any():
            continue
        level = float(h[ring].min()) - 0.35
        if level < 0.8:
            continue
        rr, cc = np.nonzero(m)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        pad = 1
        sq = np.zeros(h.shape, bool)
        half_px = max(r1 - r0, c1 - c0) / 2 + pad
        cy_, cx_ = (r0 + r1) / 2, (c0 + c1) / 2
        sr0, sr1 = int(max(0, cy_ - half_px)), int(min(rows, cy_ + half_px + 1))
        sc0, sc1 = int(max(0, cx_ - half_px)), int(min(cols, cx_ + half_px + 1))
        sq[sr0:sr1, sc0:sc1] = True
        if (sq & sea).any():
            continue
        h[m] = np.minimum(h[m], level - 2.0)
        keep_dry = sq & ~m
        h[keep_dry] = np.maximum(h[keep_dry], level + 0.3)
        mask |= m
        x = cx_ / cols * C.MAP_W
        y = cy_ / rows * C.MAP_H
        out.append((x, y, half_px / cols * C.MAP_W, level))
    return out, mask


# --- rivers (painted) -------------------------------------------------------------------------------------------------
def river_lines(water: np.ndarray) -> list:
    """[(points (n, 2) map units, half width map units)] of the rivers worth drawing, off the sea and the lakes."""
    rows, cols = water.shape
    out = []
    for name in ("ne_10m_rivers_lake_centerlines", "ne_10m_rivers_europe"):
        for f in geo.load(name):
            sr = f["properties"].get("scalerank", 12) or 12
            if sr > 9:
                continue
            half_m = 11.0 if sr <= 3 else 8.0 if sr <= 5 else 5.5 if sr <= 7 else 3.5
            for ln in geo.lines(f):
                for run in geo.clip_to_map(ln):
                    run = geo.simplify(run, 26.0 * C.M)
                    keep, cur = [], []
                    for p in run:   # cut where a point lies on water (sea, lakes)
                        r = min(rows - 1, max(0, int(p[1] / C.MAP_H * rows)))
                        c = min(cols - 1, max(0, int(p[0] / C.MAP_W * cols)))
                        if water[r, c]:
                            if len(cur) >= 2:
                                keep.append(np.asarray(cur))
                            cur = []
                        else:
                            cur.append(p)
                    if len(cur) >= 2:
                        keep.append(np.asarray(cur))
                    out += [(k, half_m * C.M) for k in keep]
    return out


# --- sectors ----------------------------------------------------------------------------------------------------------
def sector_areas(sec_raster: np.ndarray, scen: str):
    """The sectors as the engine's own outlines: (SectorArea rows, label points {sector: (x, y)})."""
    from rusemod import sectors as RS
    g = RS.Grid.over(C.MAP_W, C.MAP_H)
    lab = resize(sec_raster.astype(np.float32), g.ny, g.nx, nearest=True).astype(np.int32)
    lab = LC.majority(lab, 9).astype(np.int32)
    chains, rings, problems, pinched = RS.sector_shapes(lab, g, np)
    if problems:
        log(f"sectors: tidying {len(problems)} sector(s) the engine's way: {problems[:4]}")
        lab = RS.tidy_cells(lab, np)[0]
        chains, rings, problems, pinched = RS.sector_shapes(lab, g, np)
    for ch in chains:
        ch.scale = 1.5
    outline = RS._simple_outlines(chains, rings, g)
    rows = []
    labels = {}
    for n in sorted(outline):
        if n < 0:
            continue
        pts = outline[n]
        if len(pts) > RS.MOST_AREA_POINTS:
            raise SystemExit(f"sector {n}: {len(pts)} corners, more than {RS.MOST_AREA_POINTS}")
        rows.append(RS.SectorArea(scen, int(n), tuple((float(x), float(y)) for x, y in pts), 1))
        labels[int(n)] = RS.label_point(lab, int(n), g, np)
    missing = [SECTORS[k][0] for k in range(len(SECTORS)) if k not in outline]
    if missing:
        log(f"sectors: none left of {missing} (absorbed by a neighbour on the engine's grid)")
    log(f"sectors: {len(rows)} outlines, corners {min(len(r.points) for r in rows)}..{max(len(r.points) for r in rows)}")
    return rows, labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run the R.U.S.E. 2.0 build, writing nothing")
    ap.add_argument("--instance", help="build a playable modded copy of the game in this folder")
    ap.add_argument("--quick", action="store_true", help="leave out the ground textures and the scenery")
    ap.add_argument("--no-africa", action="store_true",
                    help="the desert towns in D-Day's buildings (on sand), not the North African set's: the map then "
                         "loads one decor set, as every shipped map does")
    ap.add_argument("--no-scenery", action="store_true",
                    help="a diagnosis build: the woods, towns and farms (scenery sections) and their cover left out")
    args = ap.parse_args()
    if args.no_africa:
        C.AFRICA_BUILDINGS = False
    from rusemod import bigmap, newmap, presets
    from rusemod.brush import Stroke, strokes_toml
    from rusemod.cover import paints_toml
    from rusemod.roadnet import Road, RoadNet, TakeOut, roads_toml
    from rusemod.scenario import Move, Place, Remove, Spawn, Start, places_toml, scenario_toml
    from rusemod.scenery import ERASE_GROUPS, ERASE_MAX, EraseArea, objects_toml, sections_toml
    from rusemod.sectors import Sectors

    mod = C.MOD
    folder = mod / "maps" / C.PACK
    if mod.exists():
        shutil.rmtree(mod)
    folder.mkdir(parents=True)
    W, H = C.MAP_W, C.MAP_H

    # --- the copied map's facts (D-Day, read-only) ---
    scen = presets.copy_scenario(C.GAME, dday.PACK, None)
    facts = presets.read_facts(C.GAME, dday.PACK, scen)
    sea_z = facts.sea
    log(f"built on {dday.PACK}: scenario {scen}, sea at z {sea_z:.0f}")

    # --- ground ---
    h, frac = relief.make(log=log, lakes_as_land=True)   # the lakes cut in by lakes() below, at their own level
    land_r = frac >= 0.5
    sea_r = ~land_r
    lake_list, lake_mask = lakes(h, sea_r)
    log(f"lakes: {len(lake_list)} with their own water level")
    water_r = sea_r | lake_mask
    lab, n = ndimage.label(land_r & ~lake_mask, np.ones((3, 3), bool))
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    reach_r = lab == (1 + int(np.argmax(sizes)))
    log(f"land: {n} pieces; the mainland (with the causeways) holds {reach_r.sum() / land_r.sum():.1%} of it")
    relief_dir = mod / "files" / "terrain"
    lo, hi = relief.heightmap_png(h, relief_dir / "europa.png")
    emit.write(relief_dir / "europa-credit.toml", emit.CREDITS)

    # --- rasters at 2 km (roads, sectors) ---
    g2 = geo.Grid(2250, 1500)
    reach2 = resize(reach_r, g2.rows, g2.cols)
    land2 = resize(land_r, g2.rows, g2.cols)
    elev1 = cached("elev_1km", lambda: elevation.on_grid(geo.Grid(4500, 3000)))
    lc1 = cached("landcover_1km", lambda: LC.on_grid(geo.Grid(4500, 3000)))
    elev2 = resize(elev1, g2.rows, g2.cols)
    sec2 = cached("sectors_2km", lambda: SEC.make(g2, land2)[0])
    ids = [s[0] for s in SECTORS]

    # --- towns, roads, HQs, depots ---
    towns = cities.even_towns(land2, g2)
    by_name = {t.name_en: t for t in towns}
    for team in placement.TEAMS.values():
        for name, _ in team:
            if name not in by_name:
                raise SystemExit(f"{name} isn't among the towns")
    cw2, ch2 = g2.cell

    def at2(a, x, y):
        return a[min(g2.rows - 1, int(y / ch2)), min(g2.cols - 1, int(x / cw2))]
    road_towns = [t for t in towns if at2(reach2, t.x, t.y)]
    hw = Image.new("L", (g2.cols, g2.rows))
    sec_hw = Image.new("L", (g2.cols, g2.rows))
    for f in geo.load("ne_10m_roads"):
        p = f["properties"]
        if p.get("type") == "Major Highway":
            geo.draw_lines(g2, geo.lines(f), 1, 1, img=hw)
        elif p.get("type") == "Secondary Highway":
            geo.draw_lines(g2, geo.lines(f), 1, 1, img=sec_hw)
    rivers2 = np.zeros((g2.rows, g2.cols), bool)
    for nm in ("ne_10m_rivers_lake_centerlines", "ne_10m_rivers_europe"):
        for f in geo.load(nm):
            if (f["properties"].get("scalerank", 12) or 12) <= 6:
                rivers2 |= geo.as_array(geo.draw_lines(g2, geo.lines(f))) > 0
    cost = RD.cost_raster(g2, reach2, elev2, rivers2 & reach2, lc1[::2, ::2] == LC.TREE, np.asarray(hw) > 0,
                          np.asarray(sec_hw) > 0)
    nodes = [RD.Node("town:" + t.name_en, t.x, t.y) for t in road_towns]
    net = RD.build(g2, cost, nodes, ROAD_BUDGET_KM, log=log)
    comps = RD.components(net)
    if len(comps[0]) != len(nodes):
        log(f"roads: {len(nodes) - len(comps[0])} town(s) not on the one network: " + ", ".join(
            nodes[i].key for c in comps[1:] for i in c)[:300])
    road_lines = RD.graph_lines(g2, net.on, nodes)
    # the engine's own road network: one piece, under its limits
    rn = RoadNet()
    order = _bfs_order(road_lines)
    road_lines = [road_lines[i] for i in order]
    for ln in road_lines:
        rn.add_road([tuple(map(float, p)) for p in ln], join=6000.0)
    parts = rn.parts()
    log(f"roads: {len(road_lines)} roads, {len(rn.points) if hasattr(rn, 'points') else '?'} network points, "
        f"{len(parts)} piece(s)")
    if len(parts) != 1:
        raise SystemExit("the road network isn't one piece")

    # rasters for placement (relief grid: 19.7 m)
    rows_r, cols_r = h.shape
    gy, gx = np.gradient(h.astype(np.float64), (W / C.M) / cols_r)
    slope_r = np.degrees(np.arctan(np.hypot(gx, gy)))
    road_img = geo.draw_lines(geo.Grid(cols_r, rows_r), road_lines, 1, 1)
    road_dist_r = ndimage.distance_transform_edt(np.asarray(road_img) == 0) * (W / C.M) / cols_r

    def at_r(a, x, y):
        return a[min(rows_r - 1, max(0, int(y / H * rows_r))), min(cols_r - 1, max(0, int(x / W * cols_r)))]
    town_r = {t.name_en: scenery_gen.TOWN_LAYOUT[1 if (t.capital and t.rank > 1) else t.rank][3] * C.M for t in towns}

    def in_town(x, y, extra=0.0):
        return any(np.hypot(t.x - x, t.y - y) < town_r[t.name_en] + extra for t in towns
                   if abs(t.x - x) < 3e5 and abs(t.y - y) < 3e5)

    def ok_hq(x, y):
        return (0 < x < W and 0 < y < H and at_r(reach_r, x, y) and at_r(slope_r, x, y) < 8.0
                and at_r(h, x, y) > 1.0 and not in_town(x, y, 40 * C.M))
    hqs = placement.place_hqs(by_name, ok_hq, road_lines)
    for q in hqs:
        log(f"HQ team {q.team} place {q.place}: {q.town} at ({q.x:.0f}, {q.y:.0f}), "
            f"{placement.nearest_on_lines(road_lines, q.x, q.y)[2] / C.M:.0f} m from a road")
    hq_xy = np.array([[q.x, q.y] for q in hqs])

    def ok_depot(x, y):
        return (0 < x < W and 0 < y < H and at_r(reach_r, x, y) and at_r(slope_r, x, y) < 10.0
                and at_r(h, x, y) > 0.8 and np.min(np.hypot(*(hq_xy - [x, y]).T)) > 120 * C.M)
    depots = placement.place_depots(road_lines, hqs, towns, ok_depot)
    log(f"depots: {len(depots)} ({sum(d.near_hq for d in depots)} by the HQs)")

    # --- terrain.toml ---
    cx, cy, r = bigmap.whole_map_reach(W, H)
    square = {"shape": "square", "edge": "hard"}
    level0 = max(facts.middle, sea_z + presets.LAND_OVER_SEA)
    strokes = [Stroke("level", cx, cy, r, level=level0, **square),
               Stroke("drain", cx, cy, r, **square),
               Stroke("paint", cx, cy, r, colour=COAT_COLOUR, **square),
               Stroke("relief", W / 2, H / 2, H / 2, level=sea_z + lo * C.M, level2=sea_z + hi * C.M, weight=1.0,
                      shape="square", edge="none", length=W / 2, relief="europa")]
    if C.SEA_BLOCKS_OWN:   # the water a thin layer to the build's movement: the mod blocks it itself (seablocks)
        strokes.append(Stroke("water", cx, cy, r, level=sea_z, block=False, shape="square", edge="hard"))
    for x, y, half, lvl in lake_list:
        strokes.append(Stroke("water", x, y, half, level=sea_z + lvl * C.M, shape="square", edge="hard",
                              block=not C.SEA_BLOCKS_OWN))
    n_tex = 0
    if not args.quick:
        ga = geo.Grid(landuse.AREA_COLS, landuse.AREA_ROWS)
        lc_a = cached("lc_area", lambda: LC.on_grid(ga))
        land_a = resize(land_r & ~lake_mask, ga.rows, ga.cols)
        real_a = resize(elev1, ga.rows, ga.cols)
        slope_a = resize(slope_r, ga.rows, ga.cols)
        sec_a = resize(sec2.astype(np.float32), ga.rows, ga.cols, nearest=True).astype(np.int32)
        south = np.isin(sec_a, [ids.index(k) for k in C.DESERT_SECTORS])
        lat_a = P.map_to_lonlat(*ga.centres())[1]
        desert = south & ~((lat_a > 34.4) & (lat_a < 35.8) & (P.map_to_lonlat(*ga.centres())[0] > 32.0)
                           & (P.map_to_lonlat(*ga.centres())[0] < 34.7))   # (Cyprus stays green)
        tx, ty = ga.centres()
        town_mask = np.zeros((ga.rows, ga.cols), bool)
        for t in towns:
            rr = town_r[t.name_en]
            r0, r1 = int((t.y - rr) / H * ga.rows), int((t.y + rr) / H * ga.rows) + 1
            c0, c1 = int((t.x - rr) / W * ga.cols), int((t.x + rr) / W * ga.cols) + 1
            r0, c0 = max(r0, 0), max(c0, 0)
            sub = np.hypot(tx[r0:r1, c0:c1] - t.x, ty[r0:r1, c0:c1] - t.y) < rr
            town_mask[r0:r1, c0:c1] |= sub
        areas, plans = landuse.make(lc_a, land_a, real_a, slope_a, south, log=log, desert=desert, towns=town_mask)
        emit.write(relief_dir / "europa-areas.png", relief.png16(areas[::-1]))
        for pl in plans:
            x0, y0, x1, y1 = pl.box
            half = max(x1 - x0, y1 - y0) / 2 / 0.85 + 2 * (W / landuse.AREA_COLS)
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            if pl.swatch:
                strokes.append(Stroke("texture", mx, my, half, shape="square", edge="hard",
                                      texture=f"swatch:dday:{pl.swatch}", turn=pl.turn, clear=False,
                                      within=f"europa:{pl.number}"))
            else:
                strokes.append(Stroke("paint", mx, my, half, shape="square", edge="hard", colour=pl.colour,
                                      clear=False, within=f"europa:{pl.number}"))
            n_tex += 1
    rivers = river_lines(resize(water_r, 1500, 2250))
    n_riv = 0
    for pts, half in rivers:
        for a, b in zip(pts[:-1], pts[1:]):
            if np.hypot(*(b - a)) < 50.0:
                continue
            strokes.append(Stroke("paint", float(a[0]), float(a[1]), float(half), shape="line", x2=float(b[0]),
                                  y2=float(b[1]), colour=RIVER_COLOUR, weight=0.9, clear=False, edge="hard"))
            n_riv += 1
    n_road = 0
    for ln in road_lines:
        ln = geo.simplify(np.asarray(ln), 7.0 * C.M)   # (the smoothed line's every corner isn't worth a stroke)
        for a, b in zip(ln[:-1], ln[1:]):
            if np.hypot(*(b - a)) < 50.0:
                continue
            strokes.append(Stroke("paint", float(a[0]), float(a[1]), 4.5 * C.M, shape="line", x2=float(b[0]),
                                  y2=float(b[1]), colour=ROAD_COLOUR, weight=0.85, clear=False, edge="hard"))
            n_road += 1
    emit.write(folder / "terrain.toml", strokes_toml(strokes, "Europe (Ode to Joy), generated by generator/build_map.py: "
                                                    "the ground flat, then the relief, the lakes, the ground's look, "
                                                    "the rivers and the roads painted."))
    log(f"terrain: {len(strokes):,} strokes ({len(lake_list)} lakes, {n_tex:,} textures, {n_riv:,} river and "
        f"{n_road:,} road segments painted)")

    # --- roads.toml ---
    emit.write(folder / "roads.toml", roads_toml([Road([tuple(map(float, p)) for p in ln], 6000.0, False, False)
                                                  for ln in road_lines],
                                                 "The road network (supply routes): every town joined, Natural Earth's "
                                                 "highways followed; drawn by the terrain's paint, not the road model.",
                                                 TakeOut(True, True)))

    # --- scenario.toml ---
    removes = [Remove(scen, i, k) for i, k in facts.items if k != "StartingPoint"]
    moves, starts = [], []
    for q in hqs:
        if q.item is not None:
            moves.append(Move(scen, q.item, "StartingPoint", q.x, q.y))   # (D-Day's item 82 has no turn)
        else:
            starts.append(Start(scen, q.team, q.x, q.y, place=q.place, rotation=q.rotation))
    for k, item in enumerate(placement.UNSEATED):   # their start dots merge with a seated HQ's
        q = hqs[k % len(hqs)]
        moves.append(Move(scen, item, "StartingPoint", q.x + 1500.0, q.y + 1500.0))
    spawns = [Spawn(scen, "DalleBatimentDepot", d.x, d.y, trucks=placement.TRUCKS) for d in depots]
    sec_rows, sec_labels = sector_areas(sec2, scen)
    emit.write(folder / "scenario.toml", scenario_toml(
        moves, starts, spawns, removes, "Europe (Ode to Joy): 8 HQs in capitals (4 v 4), supply depots along the roads, "
        "the sectors the larger countries and regions of small ones.",
        Sectors(no_sectors=(scen,), paints=tuple(sec_rows))))

    # --- places.toml + names ---
    text_rows, places = [], []
    props = {f["properties"].get("NAME_EN") or f["properties"].get("NAME"): f["properties"]
             for f in geo.load("ne_10m_populated_places")}
    for i, t in enumerate(towns, start=1):
        key = f"EU{i:04d}"
        text_rows.append({"key": f"europa.town.{i}", "game_key": key, **emit.names_of(props.get(t.name_en, {}), t.name_en)})
        places.append(Place(scen, "LabelVille", float(t.x), float(t.y + 60 * C.M), text=key))
    for n, (lx, ly) in sec_labels.items():
        sid, names, _members = SECTORS[n]
        key = f"EUS{n:03d}"
        text_rows.append({"key": f"europa.sector.{sid.lower()}", "game_key": key, **{k: v.upper() for k, v in names.items()}})
        places.append(Place(scen, "LabelMontagne", float(lx), float(ly), text=key))
    for i, (name, de, lon, lat) in enumerate(_ranges(), start=1):
        x, y = P.lonlat_to_map(lon, lat)
        if 0 < x < W and 0 < y < H:
            key = f"EUM{i:03d}"
            text_rows.append({"key": f"europa.range.{i}", "game_key": key, "us": name, "ger": de})
            places.append(Place(scen, "LabelMontagne", float(x), float(y), text=key))
    emit.write(folder / "places.toml", places_toml(places, "Town, country and mountain names (text/europa.ville_multi.csv)."))
    emit.write(mod / "text" / "europa.ville_multi.csv", emit.text_csv(text_rows))

    # --- scenery.toml, cover.toml ---
    erase = EraseArea(*presets.whole_map(facts)[:2], min(ERASE_MAX, presets.whole_map(facts)[2]),
                      tuple(ERASE_GROUPS), tuple(facts.untyped), shape="square")
    sections, cover = [], []
    if not args.quick and not args.no_scenery:
        dd = dday.extract(log=log)
        forest_r = resize(lc1 == LC.TREE, rows_r, cols_r) & land_r & ~lake_mask
        farm_r = resize(lc1 == LC.CROP, rows_r, cols_r) & land_r
        desert_ids = {ids.index(k) for k in C.DESERT_SECTORS}

        def is_desert(t):
            cyprus = 32.0 < t.lon < 34.7 and 34.4 < t.lat < 35.8
            return int(at2(sec2, t.x, t.y)) in desert_ids and not cyprus
        sg = scenery_gen.make(dd, towns, forest_r, land_r.astype(np.float32), road_dist_r, farm_r, reach_r, log=log,
                              africa=dday.africa(log=log) if C.AFRICA_BUILDINGS else None, is_desert=is_desert)
        sections, cover = sg.sections, sg.cover
    emit.write(folder / "scenery.toml", objects_toml([], "Everything of D-Day's erased; Europe's woods, towns and farms "
                                                    "placed as sections of D-Day's own.", [erase])
               + "\n" + sections_toml(sections))
    if cover:
        emit.write(folder / "cover.toml", paints_toml(cover, "Infantry hide in every town and wood (the cover layer)."))

    # --- movement.toml: the sea and the lakes kept from ground units (seablocks) ---
    if C.SEA_BLOCKS_OWN:
        from rusemod.nav import Block, blocks_toml
        px_m = (W / C.M) / cols_r
        blocked = seablocks.blocked_water(land_r & ~lake_mask, reach_r, px_m)
        zones = seablocks.circles(blocked, px_m)
        lake_core = ndimage.binary_erosion(lake_mask, iterations=1) & ~blocked
        zones += seablocks.circles(lake_core, px_m, seablocks.LAKE_RADII_M)
        emit.write(folder / "movement.toml", blocks_toml([Block(float(x), float(y), float(rad)) for x, y, rad in zones],
                                                         "The sea and the lakes, kept from ground units along a "
                                                         "simpler coast than the one drawn (generator/europa/"
                                                         "seablocks.py)."))
        log(f"movement: {len(zones):,} blocks over the sea and the lakes (surf {seablocks.SURF_M:.0f} m, smoothed "
            f"{seablocks.SMOOTH_M:.0f} m)")

    # --- map.toml, pictures, mod.toml ---
    pics = presets.preset_pictures("blank_terrain")
    emit.write(folder / presets.PICTURE, _menu_picture(h) or pics[presets.PICTURE])
    emit.write(folder / presets.WIDE_PICTURE, pics[presets.WIDE_PICTURE])
    spec = newmap.NewMap(dday.PACK, dict(C.NAME), None, presets.PICTURE, presets.WIDE_PICTURE, True, "generated",
                         "terrain", C.CELLS,
                         decor_sets=("afrique",) if (C.AFRICA_BUILDINGS and not args.quick) else (),
                         movement_pitch=C.MOVEMENT_PITCH_M, movement_least=C.MOVEMENT_LEAST_M)
    emit.write(folder / "map.toml", newmap.map_toml(spec, C.PLAYERS, "Europe (Ode to Joy): a new map of 36 x 24 "
                                                    "cells, started blank on D-Day."))
    emit.write(mod / "mod.toml", emit.mod_toml(emit.DESCRIPTION_V1))
    emit.write(mod / "CREDITS.toml", emit.CREDITS)
    for line in emit.check(mod, folder):
        log(line)
    log(f"mod written: {mod}")
    try:
        _render_preview(h, areas if not args.quick else None, plans if not args.quick else [], road_lines, rivers,
                        towns, hqs, depots, sec_rows, lake_mask)
        log(f"preview: {C.BUILD / 'map_preview.png'}")
    except Exception as exc:   # (a preview is never worth failing the build for)
        log(f"preview left out: {exc}")

    if args.check or args.instance:
        from rusemod.build import build_and_write, load_mod
        from rusemod.build import build_cache
        lines = []

        def say(line):
            lines.append(str(line))
            print(f"[{time.time() - T0:7.1f}s] {line}", flush=True)
        result = build_and_write(C.GAME, [load_mod(mod)], cache=build_cache(), say=say,
                                 instance=Path(args.instance) if args.instance else None, signature=False)
        (C.BUILD / "build_log.txt").write_text("\n".join(lines), encoding="utf-8")
        log(f"build: {len(result.errors)} error(s)")
        return 2 if result.errors else 0
    return 0


SWATCH_RGB = {"wheat": (176, 158, 92), "ploughed": (122, 96, 66), "green_crop": (104, 128, 62), "grass": (92, 118, 58),
              "light_grass": (120, 138, 72), "dark_grass": (70, 94, 46), "earth": (128, 110, 84),
              "dark_earth": (92, 78, 60), "sand": (196, 176, 128), "mud": (88, 82, 64), "forest_floor": (46, 72, 38),
              "rock": (128, 124, 118)}


def _render_preview(h, areas, plans, road_lines, rivers, towns, hqs, depots, sec_rows, lake_mask) -> None:
    """build/map_preview.png: the map as drawn from above (3000 x 2000)."""
    from PIL import ImageDraw, ImageFont
    PW, PH = 3000, 2000
    sx, sy = PW / C.MAP_W, PH / C.MAP_H
    hh = resize(h, PH, PW)
    gy, gx = np.gradient(hh.astype(np.float64), (C.MAP_W / C.M) / PW)
    shade = np.clip(0.78 + (-gx + gy) * 0.55, 0.45, 1.25)
    if areas is not None:
        table = np.zeros((int(areas.max()) + 1, 3), np.float32)
        table[0] = (92, 118, 58)
        for pl in plans:
            table[pl.number] = SWATCH_RGB.get(pl.swatch, (233, 237, 240))
        a = np.asarray(Image.fromarray(areas).resize((PW, PH), Image.NEAREST))
        rgb = table[a]
    else:
        c = np.clip(hh / 100, 0, 1)[..., None]
        rgb = (np.array([92, 118, 58]) * (1 - c) + np.array([150, 140, 120]) * c).astype(np.float32)
    rgb = rgb * shade[..., None]
    water = (hh < 0) | resize(lake_mask, PH, PW)
    d = np.clip(-hh / 26, 0, 1)
    sea_rgb = np.stack([70 - 40 * d, 110 - 50 * d, 150 - 40 * d], -1)
    rgb[water] = sea_rgb[water]
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(img)
    for pts, half in rivers:
        dr.line([(x * sx, y * sy) for x, y in pts], fill=(52, 80, 110), width=2 if half > 6 * C.M else 1)
    for ln in road_lines:
        dr.line([(x * sx, y * sy) for x, y in ln], fill=(235, 220, 170), width=2)
    for r in sec_rows:
        pts = [(x * sx, y * sy) for x, y in r.points]
        dr.line(pts + pts[:1], fill=(255, 255, 255), width=1)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
        big = ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        font = big = ImageFont.load_default()
    for dp in depots:
        x, y = dp.x * sx, dp.y * sy
        dr.rectangle([x - 3, y - 3, x + 3, y + 3], fill=(250, 200, 30), outline=(0, 0, 0))
    for t in towns:
        x, y = t.x * sx, t.y * sy
        r = (6, 5, 4, 3)[t.rank]
        dr.ellipse([x - r, y - r, x + r, y + r], fill=(40, 40, 40), outline=(255, 255, 255))
        if t.rank <= 2 or t.capital:
            dr.text((x + 6, y - 8), t.name_en, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for q in hqs:
        x, y = q.x * sx, q.y * sy
        col = (40, 110, 230) if q.team == 1 else (220, 50, 40)
        dr.polygon([(x, y - 14), (x + 12, y + 8), (x - 12, y + 8)], fill=col, outline=(255, 255, 255))
        dr.text((x + 14, y + 2), f"HQ {q.town}", fill=col, font=big, stroke_width=2, stroke_fill=(255, 255, 255))
    img.save(C.BUILD / "map_preview.png")
    img.resize((1500, 1000), Image.LANCZOS).save(C.BUILD / "map_preview_small.png")


def _bfs_order(lines: list) -> list:
    """The roads in an order where each one's first end touches a road before it (the engine joins only to roads
    already added), breadth first from the first; a road whose LAST end touches is turned round."""
    if not lines:
        return []
    ends = {}
    for i, ln in enumerate(lines):
        for k in (0, -1):
            ends.setdefault((round(ln[k][0]), round(ln[k][1])), []).append(i)
    done, order, queue = set(), [], [0]
    done.add(0)
    while queue or len(done) < len(lines):
        if not queue:
            nxt = next(i for i in range(len(lines)) if i not in done)
            done.add(nxt)
            queue.append(nxt)
        i = queue.pop(0)
        order.append(i)
        for k in (0, -1):
            for j in ends.get((round(lines[i][k][0]), round(lines[i][k][1])), []):
                if j not in done:
                    done.add(j)
                    a = (round(lines[j][0][0]), round(lines[j][0][1]))
                    if a not in {(round(lines[i][0][0]), round(lines[i][0][1])),
                                 (round(lines[i][-1][0]), round(lines[i][-1][1]))}:
                        lines[j] = lines[j][::-1]
                    queue.append(j)
    return order


def _ranges() -> list:
    """Mountain ranges to name: (English, German, lon, lat) from Natural Earth's geography regions."""
    out = []
    for f in geo.load("ne_10m_geography_regions_points"):
        p = f["properties"]
        if (p.get("FEATURECLA") or p.get("featurecla") or "").lower() not in ("range/mtn", "range/mtns"):
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        if not geo.in_bbox(lon, lat) or (p.get("SCALERANK") or p.get("scalerank") or 9) > 5:
            continue
        name = p.get("NAME_EN") or p.get("NAME") or p.get("name")
        out.append((name, p.get("NAME_DE") or name, lon, lat))
    return out


def _menu_picture(h: np.ndarray):
    """The big menu picture (640 x 360): the relief shaded, Europe framed 16:9."""
    from rusemod.dxt import png_bytes
    hh = h.astype(np.float64)
    gy, gx = np.gradient(hh, 19.7)
    sh = np.clip(0.55 + (-gx + gy) * 0.9, 0, 1)
    c = np.clip(hh / 100, 0, 1)
    rgb = np.stack([0.25 + 0.55 * c, 0.45 + 0.3 * c, 0.2 + 0.25 * c], 2) * sh[..., None]
    d = np.clip(-hh / 26, 0, 1)
    sea = hh < 0
    rgb[sea] = np.stack([0.25 - 0.15 * d[sea], 0.45 - 0.25 * d[sea], 0.65 - 0.2 * d[sea]], 1)
    img = Image.fromarray((rgb * 255).astype(np.uint8))
    w, hgt = img.size
    crop_h = int(w * 9 / 16)
    top = max(0, (hgt - crop_h) // 2)
    img = img.crop((0, top, w, top + crop_h)).resize((1280, 720), Image.LANCZOS)
    try:
        return png_bytes(img.tobytes(), 1280, 720)
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
