"""v2: D-Day's own collision and hiding under the tiles Europe is laid with (playtest, 2026-11-07: "the towns have no
collision, the woods probably don't either, and units can't hide in the woods").

The tiles are placed by reference ([[section]] block = N), so none of their objects reaches the build's per-object
steps, and D-Day's collision and hiding never came from its objects anyway: Eugen drew them as data in mapinfo.win
(research of 2026-11-07, measured on D-Day). This module copies that data from under each tile's D-Day place to under
each hex it is laid on, by the same transform the scenery places the tile with (the tile's own frame: D-Day's place
and turn, ddaytiles.Tile.best, against the hex's middle and turn, scenery._placed):

  - hiding (cover.toml [picture]): D-Day's cover grid bits 0x08 (in forest: units hide) and 0x04 (blocked: sight and
    direct fire stop, the AI's no-go) under every hex with a tile, a wood no tile covers (a mountain forest, a wooded
    coast or river hex) in forest all over, nothing on water. One whole-map picture at the grown grid's own cell
    size: no circle paints, which landed 1.5 times too far south on the grown map's grid (its box isn't square: the
    research's "hide" report);
  - towns (movement.toml [[local_map]]): D-Day's towns are solid through local maps (44 on D-Day, houses and yards
    closed to infantry and vehicles alike, the streets open). Each town gets an owner disc (town_discs: one a town,
    or one for each of its parts as D-Day lays them where a bridge, an HQ or a depot leaves one too little room) and
    in it a local map: D-Day's walkability under each town tile, sampled once in the tile's frame (TOWN_RES_M), laid
    at the hex and cut into discs taken out of the disc, the tile's road lines and the map's roads kept open, the
    sea in it closed (local_maps); round the town hexes the disc keeps the ground the file's own blocks left (the
    build starts the local map from it). What a disc can't hold is closed in the main graph instead (town_rest);
  - woods (movement.toml [[block]] and [[open]], vehicles only): D-Day's vehicles' graph has holes where its woods
    are, its infantry's none. Every forest tile's vehicle closure (sampled at WOOD_RES_M, smoothed, cut into discs)
    laid at each of its hexes but near a town, then lanes opened along every road through them so the roads stay
    drivable, D-Day's clearings in them opened (wood_opens), and tracks through them to the ground they would cut
    off from the rest (wood_tracks).

check() runs the result on the engine's own movement code (a grown D-Day lattice, the mod's blocks, the local maps,
the roads) without a game build: the budget of the 16-bit graphs, that the towns, HQs, depots and bridges stay
reachable and that no road by a town is cut.
"""
from __future__ import annotations

import math
import pickle
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import config as C
from . import ddaytiles as T
from . import hexplan as HP

PICTURE = "cover.png"            # the cover picture, beside cover.toml in the map's folder
COVER_BITS = 0x0C                # the grid bits copied from D-Day: 0x08 in forest (hiding), 0x04 blocked (sight, fire)
FOREST_BIT = 0x08
BLOCKED_BIT = 0x04
CACHE = C.BUILD / "v2_collision_dday.pkl"
CACHE_VERSION = 1                # (1: town walkability at TOWN_RES_M, wood vehicle closure at WOOD_RES_M, cover shares)
TOWN_RES_M = 1.0                 # D-Day's walkability under a town tile sampled this far apart (its streets 8-12 m)
WOOD_RES_M = 2.0                 # ... under a forest tile (the vehicles' main graph fills back no circle under 40 m)


def log_none(*_a) -> None:
    pass


# --- D-Day's data, read once ----------------------------------------------------------------------------------------
def dday_mapinfo() -> bytes:
    """D-Day's mapinfo.win as the game ships it (read only)."""
    from rusemod.build import find_pack
    from rusemod.cover import member
    from rusemod.edat import Edat
    from . import dday
    with Edat.open(str(find_pack(C.GAME, "DataMap_Win.dat"))) as a:
        return bytes(a.read(a.find(member(dday.PACK))))


def _grid(win: bytes) -> tuple[np.ndarray, tuple]:
    """A cover grid as an array [row, column] (rows going south) and its box (x0, y0, width, height)."""
    from rusemod import cover
    g = cover.grid(win)
    r = g["size"]
    return np.frombuffer(g["cells"], np.uint8).reshape(r, r), g["box"]


def _at_grid(cells: np.ndarray, box: tuple, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The grid's cell bytes at points (map units); 0 off the grid."""
    r = cells.shape[0]
    x0, y0, w, h = box
    cx = np.floor((x - x0) / w * r).astype(np.int64)
    cy = np.floor((y - y0) / h * r).astype(np.int64)
    ok = (cx >= 0) & (cx < r) & (cy >= 0) & (cy < r)
    out = np.zeros(x.shape, np.uint8)
    out[ok] = cells[cy[ok], cx[ok]]
    return out


def hex_grid(step: float) -> tuple[np.ndarray, np.ndarray]:
    """A square grid `step` (map units) apart over a lattice hex about (0, 0) in its own frame: the coordinates along
    each axis (the same both ways), and which points lie inside the hex ([y, x])."""
    return T._hex_points(step)


def _rot(deg: float) -> tuple[float, float]:
    """cos and sin of a turn in degrees."""
    a = math.radians(deg)
    return math.cos(a), math.sin(a)


def from_local(lx, ly, hx_x: float, hx_y: float, hx_turn: float):
    """Points of a tile's own frame (about its middle) to the map, on a hex laid with it (its middle hx_x, hx_y,
    turned hx_turn degrees), as the scenery places the tile's block there (scenery._placed). With a tile's D-Day place
    (Tile.best: x, y, turn) the same points on D-Day: every used tile's place there is a plain turn (measured
    2026-11-07), so a hex's point is D-Day's point at its tile's place turned by the D-Day turn less the hex's."""
    c, s = _rot(hx_turn)
    lx, ly = np.asarray(lx, float), np.asarray(ly, float)
    return hx_x + c * lx - s * ly, hx_y + s * lx + c * ly


def dday_samples(town_ids, wood_ids, log=print) -> dict:
    """D-Day's own data under its tiles, each in its own frame (cached in CACHE, CACHE_VERSION):
    {"town": {tile: {"inf": walkable [y, x], "veh": ..., "inside": the hex}} at TOWN_RES_M,
     "wood": {tile: {"veh": ..., "inside": ..., "cover": share of the hex in forest, "closed": share closed to
     vehicles}} at WOOD_RES_M}. Walkable as the game decides it (nav.Graph.walkable: a town's local map where it has
    one), read at each point of the tile's place on D-Day."""
    got = {}
    if CACHE.exists():
        try:
            got = pickle.loads(CACHE.read_bytes())
        except (OSError, pickle.UnpicklingError, EOFError):
            got = {}
        if got.get("version") != CACHE_VERSION:
            got = {}
    got.setdefault("version", CACHE_VERSION)
    town, wood = got.setdefault("town", {}), got.setdefault("wood", {})
    need_t = [t for t in sorted(set(town_ids)) if t not in town]
    need_w = [t for t in sorted(set(wood_ids)) if t not in wood]
    if not need_t and not need_w:
        return got
    from rusemod.nav import Graph
    from ruse_mod_engine import sdb
    t0 = time.time()
    tiles = T.load(log_none)
    win = dday_mapinfo()
    bufs = sdb.split_mapinfo(win)[1]
    graphs = {"inf": Graph.read(bufs[1]), "veh": Graph.read(bufs[2])}
    cells, box = _grid(win)
    for tid, res, out, which in ([(t, TOWN_RES_M, town, ("inf", "veh")) for t in need_t]
                                 + [(t, WOOD_RES_M, wood, ("veh",)) for t in need_w]):
        g, inside = hex_grid(res * C.M)
        gx, gy = np.meshgrid(g, g)
        bx, by, bt = tiles[tid].best
        X, Y = from_local(gx, gy, bx, by, bt)
        rec = {"inside": inside, "res": res}
        for k in which:
            walk = np.zeros(inside.shape, bool)
            gr = graphs[k]
            for r, q in zip(*np.nonzero(inside)):
                walk[r, q] = gr.walkable(float(X[r, q]), float(Y[r, q]))
            rec[k] = walk
        bits = _at_grid(cells, box, X, Y)
        rec["cover"] = float(((bits & FOREST_BIT) != 0)[inside].mean())
        rec["closed"] = float((~rec["veh"])[inside].mean())
        out[tid] = rec
    C.BUILD.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(got))
    log(f"collision: D-Day's walkability read under {len(need_t)} town and {len(need_w)} wood tile(s) "
        f"({time.time() - t0:.0f} s)")
    return got


# --- the lattice, for whole rasters at once -------------------------------------------------------------------------
def sites(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ddaytiles.site_of for arrays of points: each point's lattice site (the hex holding it), as (i, j)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - T.ORIGIN[0], y - T.ORIGIN[1]
    jf = dx / T.BJ[0]
    i_f = (dy - jf * T.BJ[1]) / T.BI[1]
    i0, j0 = np.floor(i_f).astype(np.int64), np.floor(jf).astype(np.int64)
    best = np.full(x.shape, np.inf)
    bi, bj = i0.copy(), j0.copy()
    for ai in (0, 1):
        for aj in (0, 1):
            for di, dj in ((0, 0), (1, -1), (-1, 1)):
                ii, jj = i0 + ai + di, j0 + aj + dj
                sx = T.ORIGIN[0] + ii * T.BI[0] + jj * T.BJ[0]
                sy = T.ORIGIN[1] + ii * T.BI[1] + jj * T.BJ[1]
                d = (sx - x) ** 2 + (sy - y) ** 2
                better = d < best
                best = np.where(better, d, best)
                bi, bj = np.where(better, ii, bi), np.where(better, jj, bj)
    return bi, bj


class HexTable:
    """The plan's hexes as arrays over their (i, j) range, to look many points up at once: `of(i, j)` gives each
    point's row in the table (-1 off the plan)."""

    def __init__(self, plan: HP.Plan):
        keys = sorted(plan.hexes)
        self.hexes = [plan.hexes[k] for k in keys]
        ii = np.array([k[0] for k in keys])
        jj = np.array([k[1] for k in keys])
        self.i0, self.j0 = int(ii.min()) - 1, int(jj.min()) - 1
        self.ni, self.nj = int(ii.max()) - self.i0 + 2, int(jj.max()) - self.j0 + 2
        self.index = np.full((self.ni, self.nj), -1, np.int64)
        self.index[ii - self.i0, jj - self.j0] = np.arange(len(keys))
        self.x = np.array([h.x for h in self.hexes])
        self.y = np.array([h.y for h in self.hexes])
        self.turn = np.array([float(h.turn % 360) for h in self.hexes])

    def of(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        a, b = i - self.i0, j - self.j0
        ok = (a >= 0) & (a < self.ni) & (b >= 0) & (b < self.nj)
        out = np.full(i.shape, -1, np.int64)
        out[ok] = self.index[a[ok], b[ok]]
        return out


# --- (a) the cover picture ------------------------------------------------------------------------------------------
def picture_box() -> tuple[tuple, tuple]:
    """((x0, y0, x1, y1), (columns, rows)): the picture one pixel a cell of the grown cover grid (bigmap.grow_mapinfo:
    square over the map's long side, centred, grid_r cells of 5.5 m), over the cells whose middles lie on the map
    (cover.cell_box: (0, 480)-(5,898,240, 3,931,680) at 4,096 x 2,730). A picture over the map itself, (0, 0) to
    (MAP_W, MAP_H) at 4,096 x 2,731, read each cell's bits up to 2.8 m off its middle and one of its rows was never
    laid: the map is 2,730.67 cells tall (review 2026-11-08)."""
    from rusemod import bigmap, cover
    size = (C.MAP_W, C.MAP_H)
    return cover.cell_box(bigmap.square_corners(size), bigmap.grid_r(max(size)), size)


def whole_cover(hx) -> bool:
    """A hex in forest all over: a mountain forest no tile covers (hexdress.mountain_spots dresses it with small woods
    and groups of trees; D-Day has no mountain tile to copy from), or a wooded coast or river hex no tile covers
    (hexdress.clump_spots lays D-Day's small woods 131-133 on it 60 m apart, groups of trees by the water: 291 hexes,
    30 % of the map's woods, had no hiding, review 2026-11-08). The rocky mountain hexes stay open ground."""
    from .hexdress import _mountain_free
    return ((hx.cls == "mforest" and _mountain_free(hx))
            or (hx.cls == "forest" and hx.tile is None and hx.kind in (HP.COAST, HP.RIVER)))


def cover_picture(plan: HP.Plan, tiles: dict, dry: np.ndarray, log=print) -> np.ndarray:
    """The cover picture [row, column] (over picture_box, row 0 at its north edge, uint8: a pixel's value its
    cell's bits): each pixel's hex (the lattice site nearest its middle); a hex with a tile takes D-Day's own bits 0x08 and 0x04
    from under the same point of the tile at its D-Day place (from_local), a wood no tile covers (whole_cover) 0x08
    all over, every other hex nothing; nothing where `dry` (a raster over the map, north row first: land that isn't a
    river) says water."""
    t0 = time.time()
    (px0, py0, px1, py1), (cols, rows) = picture_box()
    cells, box = _grid(dday_mapinfo())
    table = HexTable(plan)
    mode = np.zeros(len(table.hexes), np.uint8)       # 0 nothing, 1 its tile's D-Day bits, 2 in forest all over
    bx, by, bt = np.zeros(len(mode)), np.zeros(len(mode)), np.zeros(len(mode))
    for n, hx in enumerate(table.hexes):
        if hx.kind == HP.WATER:
            continue
        t = tiles.get(hx.tile) if hx.tile is not None else None
        if t is not None and t.best is not None:
            mode[n] = 1
            bx[n], by[n], bt[n] = t.best
        elif whole_cover(hx):
            mode[n] = 2
    out = np.zeros((rows, cols), np.uint8)
    xs = px0 + (np.arange(cols) + 0.5) * ((px1 - px0) / cols)
    dr, dc = dry.shape
    dcol = np.minimum((xs / C.MAP_W * dc).astype(np.int64), dc - 1)
    chunk = 128
    for r0 in range(0, rows, chunk):
        ys = py0 + (np.arange(r0, min(rows, r0 + chunk)) + 0.5) * ((py1 - py0) / rows)
        X, Y = np.meshgrid(xs, ys)
        n = table.of(*sites(X, Y))
        m = np.where(n >= 0, mode[np.maximum(n, 0)], 0)
        k = np.maximum(n, 0)
        rot = np.radians(bt[k] - table.turn[k])
        c, s = np.cos(rot), np.sin(rot)
        dx, dy = X - table.x[k], Y - table.y[k]
        bits = _at_grid(cells, box, bx[k] + c * dx - s * dy, by[k] + s * dx + c * dy) & COVER_BITS
        v = np.where(m == 1, bits, np.where(m == 2, FOREST_BIT, 0)).astype(np.uint8)
        drow = np.minimum((ys / C.MAP_H * dr).astype(np.int64), dr - 1)
        v[~dry[drow][:, dcol]] = 0
        out[r0:r0 + len(ys)] = v
    log(f"cover picture: {cols} x {rows} ({time.time() - t0:.0f} s): in forest {((out & FOREST_BIT) != 0).mean():.1%}"
        f", blocked {((out & BLOCKED_BIT) != 0).mean():.1%} of the map")
    return out


def cover_toml(header: str = "") -> str:
    """cover.toml's [picture] table over the whole map (MOD_FORMAT §8), its box picture_box's: the picture sets both
    layers."""
    lines = [f"# {line}" for line in header.splitlines()] + ([""] if header else [])
    lines += ["[picture]", f'file = "{PICTURE}"', 'layers = ["cover", "blocked"]',
              "box = [" + ", ".join(repr(float(v)) for v in picture_box()[0]) + "]", ""]
    return "\n".join(lines)


def picture_png(pic: np.ndarray) -> bytes:
    """The picture as an 8-bit greyscale PNG (each pixel's value its cell's bits)."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(pic, "L").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


SHARE_STEP_M = 4.0               # cover_shares samples each hex this far apart


def cover_shares(pic: np.ndarray, plan: HP.Plan, tiles: dict) -> dict:
    """{kind: (hexes, share in forest, share blocked, the same two on D-Day under the same tiles (None: no tile))} of
    the picture over the plan's wood, marsh, farm and town hexes, its mountain forests and the woods on its coasts and
    rivers no tile covers (whole_cover), to set beside D-Day's (research 2026-11-07, D-Day's every place: woods 73 %
    in forest, marshes 76 %, farms 10.5 %, towns 11 % and 37-43 % blocked)."""
    rows, cols = pic.shape
    (px0, py0, px1, py1), _size = picture_box()
    cells, box = _grid(dday_mapinfo())
    g, inside = hex_grid(SHARE_STEP_M * C.M)
    gx, gy = np.meshgrid(g, g)
    gx, gy = gx[inside], gy[inside]
    sums: dict = {}
    for _k, hx in sorted(plan.hexes.items()):
        if hx.kind == HP.WATER:
            continue
        kind = ("town" if hx.town is not None else "wood" if hx.tile in WOOD_TILES else "marsh" if hx.tile in T.MARSH
                else "farm" if hx.tile in T.FARM else None if not whole_cover(hx)
                else "mountain forest" if hx.cls == "mforest" else "coast and river wood")
        if kind is None:
            continue
        X, Y = from_local(gx, gy, hx.x, hx.y, hx.turn % 360)
        v = pic[np.clip(((Y - py0) / (py1 - py0) * rows).astype(np.int64), 0, rows - 1),
                np.clip(((X - px0) / (px1 - px0) * cols).astype(np.int64), 0, cols - 1)]
        s = sums.setdefault(kind, [0, 0, 0, 0, 0])
        s[0] += 1
        s[1] += ((v & FOREST_BIT) != 0).mean()
        s[2] += ((v & BLOCKED_BIT) != 0).mean()
        t = tiles.get(hx.tile) if hx.tile is not None else None
        if t is not None and t.best is not None:
            d = _at_grid(cells, box, *from_local(gx, gy, *t.best))
            s[3] += ((d & FOREST_BIT) != 0).mean()
            s[4] += ((d & BLOCKED_BIT) != 0).mean()
    return {k: (n, f / n, b / n) + ((fd / n, bd / n) if k not in ("mountain forest", "coast and river wood")
                                    else (None, None))
            for k, (n, f, b, fd, bd) in sums.items()}


# --- discs over a raster ----------------------------------------------------------------------------------------------
def disc_cover(mask: np.ndarray, least_px: float, grow_px: float = 0.0) -> list[tuple[float, float, float]]:
    """Discs (column, row, radius: pixels, about pixel centres) over the True pixels of `mask`, the greedy way: the
    pixel deepest inside first, a disc as wide as it lies deep (to the nearest False pixel's edge), every pixel it
    holds taken; then the deepest left, and so on down to `least_px`. Each disc grown by `grow_px` (over the edge,
    into the False pixels). What is narrower than `least_px` is left uncovered."""
    if not mask.any():
        return []
    dt = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] - 0.5   # to the nearest False pixel's edge
    rows, cols = mask.shape
    deep = dt.ravel()
    cand = np.flatnonzero(mask.ravel() & (deep >= least_px))
    order = cand[np.argsort(-deep[cand], kind="stable")]
    covered = np.zeros(mask.shape, bool)
    flat = covered.ravel()
    out = []
    for p in order:
        if flat[p]:
            continue
        r = float(deep[p])
        y, x = divmod(int(p), cols)
        k = int(r)
        y0, y1, x0, x1 = max(0, y - k), min(rows, y + k + 1), max(0, x - k), min(cols, x + k + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        covered[y0:y1, x0:x1] |= (yy - y) ** 2 + (xx - x) ** 2 <= r * r
        out.append((float(x), float(y), r + grow_px))
    return out


def raster_discs(discs, step: float, x0: float, y0: float) -> list[tuple[float, float, float]]:
    """disc_cover's discs on the map: pixel (column, row) at x0 + column * step, y0 + row * step (map units)."""
    return [(x0 + cx * step, y0 + cy * step, r * step) for cx, cy, r in discs]


# --- (c) woods: closed to vehicles ------------------------------------------------------------------------------------
WOOD_TILES = tuple(T.FOREST) + tuple(T.FOREST_ROADS)   # D-Day's forest tiles (not the farm woodlots 83, 84 and 86,
#                                                        nor its small woods 131-133 or marshes: their vehicle
#                                                        closure cut whole regions off, research 2026-11-07)
WOOD_MOSTLY = 0.5                # ... each closed to vehicles over at least this share of its hex on D-Day, and in
#                                  forest as much (measured: 0.56-0.93 in forest, 0.59-0.94 closed)
WOOD_SMOOTH_M = 6.0              # the closure closed and opened by this (game metres): a clearing or a tongue of wood
#                                  narrower than twice it gets no circle of the main graph (least 40 m) either way
WOOD_DISC_MIN_M = 8.0            # the discs over it this wide at least (smaller ones cost circles and change nothing
#                                  the 40 m refill could tell)
WOOD_DISC_GROW_M = 1.0           # ... each grown by this, so neighbours meet
LANE_M = 8.0                     # every road through the woods opened to vehicles by circles this wide (a lane of
#                                  12-16 m: open_ground grows circles of 4.9 m and more on the 2.5 m grid inside them)
LANE_STEP_M = 6.0                # ... this far apart along it
LANE_NEAR_M = C.MOVEMENT_LEAST_M  # ... wherever a wood's block comes this near the road: the main graph fills the
#                                  ground back with no circle smaller (map.toml movement_least), so D-Day's own lane
#                                  through a forest road tile (20-30 m wide) would get none
LANE_WATER_M = 2.0               # ... none closer than this to the water (an open taking in water stands units on the
#                                  riverbed: the build warns)
WOOD_TOWN_CLEAR_M = 100.0        # no wood closed this near a town's owner disc: the local map takes the main graph's
#                                  ground inside it and fills it back round it with circles of movement_least (40 m)
#                                  only (of the ground 5 m round the discs 51 % kept, 15 m 75 %, 30 m 86 %, 80 m 97 %),
#                                  so a town in the woods kept no main ground at its rim for vehicles ("no way in":
#                                  Frankfurt's single hex), or walled the ground between it and a wood off (Nizhny
#                                  Novgorod at 60 m, 2026-11-08); a clearing round every town instead


def wood_tiles(samples: dict) -> list[int]:
    """The forest tiles whose vehicle closure is copied (WOOD_TILES, WOOD_MOSTLY)."""
    return [t for t in WOOD_TILES if t in samples["wood"] and samples["wood"][t]["closed"] >= WOOD_MOSTLY
            and samples["wood"][t]["cover"] >= WOOD_MOSTLY]


def wood_discs(samples: dict, ids) -> dict:
    """{tile: [(x, y, r) in its own frame]}: each forest tile's vehicle closure on D-Day (WOOD_RES_M), smoothed
    (WOOD_SMOOTH_M) and cut into discs (WOOD_DISC_MIN_M, WOOD_DISC_GROW_M)."""
    out = {}
    for t in ids:
        rec = samples["wood"][t]
        step = rec["res"] * C.M
        closed = rec["inside"] & ~rec["veh"]
        k = max(1, int(round(WOOD_SMOOTH_M / rec["res"])))
        disk = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k
        pad = k + 1
        m = np.pad(closed, pad)
        m = ndimage.binary_opening(ndimage.binary_closing(m, disk), disk)[pad:-pad, pad:-pad] & rec["inside"]
        g, _inside = hex_grid(step)
        out[t] = raster_discs(disc_cover(m, WOOD_DISC_MIN_M / rec["res"], WOOD_DISC_GROW_M / rec["res"]), step,
                              float(g[0]), float(g[0]))
    return out


def wood_blocks(plan: HP.Plan, discs: dict, towns: list = ()) -> list[tuple[float, float, float]]:
    """The forest tiles' discs laid at every hex with one (map units), but none within WOOD_TOWN_CLEAR_M of a town's
    owner disc (`towns`: town_discs)."""
    out = []
    for _k, hx in sorted(plan.hexes.items()):
        if hx.tile in discs and hx.town is None:
            d = np.asarray(discs[hx.tile], float).reshape(-1, 3)
            x, y = from_local(d[:, 0], d[:, 1], hx.x, hx.y, hx.turn % 360)
            out += [(round(float(a), 1), round(float(b), 1), round(float(r), 1))
                    for a, b, r in zip(x, y, d[:, 2])]
    if towns and out:
        b = np.asarray(out)
        t = np.asarray([(x, y, r) for x, y, r, _k in towns])
        clear = np.ones(len(b), bool)
        for x, y, r in t:
            clear &= np.hypot(b[:, 0] - x, b[:, 1] - y) >= r + b[:, 2] + WOOD_TOWN_CLEAR_M * C.M
        out = [z for z, ok in zip(out, clear) if ok]
    return out


CLEARING_MIN_M = 12.0            # D-Day's ground open to vehicles in a forest tile given back (vehicles [[open]]) where
#                                  a disc this wide fits in it: between the wood's blocks the main graph fills back no
#                                  circle under movement_least (40 m), so without them a clearing or a track narrower
#                                  than 80 m was closed (the tiles' vehicle-open share 0.00-0.11 against D-Day's
#                                  0.06-0.41, review 2026-11-08); at 12 m about 4,200 discs give back two thirds of it,
#                                  at 8 m 7,100 (most of the rest: tracks a few metres wide), past the graph's budget


def wood_clearings(samples: dict, ids) -> dict:
    """{tile: [(x, y, r) in its own frame]}: each forest tile's ground open to vehicles on D-Day (WOOD_RES_M) cut into
    discs CLEARING_MIN_M wide at least (disc_cover), inside its hex."""
    out = {}
    for t in ids:
        rec = samples["wood"][t]
        step = rec["res"] * C.M
        g, _inside = hex_grid(step)
        out[t] = raster_discs(disc_cover(rec["inside"] & rec["veh"], CLEARING_MIN_M / rec["res"]), step,
                              float(g[0]), float(g[0]))
    return out


def wood_opens(plan: HP.Plan, clearings: dict, woods: list, water_m) -> list[tuple[float, float, float]]:
    """The forest tiles' clearings (wood_clearings) laid at every hex with one, as wood_blocks lays their blocks, where
    a block of `woods` (wood_blocks') comes within LANE_NEAR_M (elsewhere the ground is open already: a hex by a town),
    none within LANE_WATER_M of the water (`water_m` as lanes')."""
    from scipy.spatial import cKDTree
    if not woods:
        return []
    b = np.asarray(woods, float)
    tree = cKDTree(b[:, :2])
    rmax = float(b[:, 2].max())
    reach = LANE_NEAR_M * C.M
    out = []
    for _k, hx in sorted(plan.hexes.items()):
        if hx.tile not in clearings or hx.town is not None or not clearings[hx.tile]:
            continue
        d = np.asarray(clearings[hx.tile], float).reshape(-1, 3)
        x, y = from_local(d[:, 0], d[:, 1], hx.x, hx.y, hx.turn % 360)
        for a, c, r, near in zip(x, y, d[:, 2], tree.query_ball_point(np.column_stack([x, y]), rmax + reach + d[:, 2])):
            if near and np.any(np.hypot(b[near, 0] - a, b[near, 1] - c) < b[near, 2] + r + reach):
                out.append((round(float(a), 1), round(float(c), 1), round(float(r), 1)))
    if not out:
        return []
    z = np.asarray(out)
    keep = water_m(z[:, 0], z[:, 1]) >= z[:, 2] / C.M + LANE_WATER_M
    return [p for p, ok in zip(out, keep) if ok]


TRACK_RES_M = 10.0               # wood_tracks' rasters this fine
TRACK_LEAST_M = C.MOVEMENT_LEAST_M  # ... ground narrower than twice this between blocks taken for closed there (the
#                                  main graph fills it back with no circle under movement_least)
TRACK_MIN_HA = 5.0               # ... a piece of ground the woods cut off from the rest for vehicles this big or more
#                                  gets a track to it
TRACK_DEEP_M = 60.0              # ... which runs from ground this deep in the piece to ground this deep in the rest
#                                  (the rasters' edge of the ground is not the graph's: a track ending at it stopped
#                                  7 m short of the ground units stood on, and opened nothing, 2026-11-08)
TOWN_RING_LOST_M = 100.0         # wood_tracks: a town disc and this ring round it no way through for vehicles
TRACK_TOWN_M = 200.0             # ... and keeps this far off every town's disc: a town's local map takes the main
#                                  graph's ground in it and the far side of every main circle reaching into it (up to
#                                  225 m across on the grown lattice), filled back with circles of movement_least only,
#                                  and a track that came in 147 m from a town's rim was cut off by it with the ground
#                                  it led to (59 circles: the build refused the towns, 2026-11-08)


def _disc_raster(zones, shape: tuple, res: float) -> np.ndarray:
    """The discs `zones` ((x, y, r) map units) on a raster over the map ([row, column], pixels `res` map units, row 0
    at the north edge): the pixels whose middles they hold."""
    out = np.zeros(shape, bool)
    for x, y, r in zones:
        c0, c1 = max(0, int((x - r) / res)), min(shape[1], int((x + r) / res) + 2)
        r0, r1 = max(0, int((y - r) / res)), min(shape[0], int((y + r) / res) + 2)
        if c0 < c1 and r0 < r1:
            yy, xx = np.ogrid[r0:r1, c0:c1]
            out[r0:r1, c0:c1] |= ((xx + 0.5) * res - x) ** 2 + ((yy + 0.5) * res - y) ** 2 <= r * r
    return out


def wood_tracks(shut: list, woods: list, along_roads: list, water_m, towns: list = (),
                log=print) -> list[tuple[float, float, float]]:
    """Vehicles' opens (LANE_M wide, LANE_STEP_M apart) along a track through the woods to every piece of ground
    (TRACK_MIN_HA or more) the woods cut off from the rest for vehicles but not for infantry: the north-east's forests
    left 870 ha with a town in it reached by vehicles over one bridge only (2026-11-08), and the build takes ground
    no unit reaches out before it lays the bridges (nav.apply_blocks), so that bridge led nowhere. Worked out on
    rasters TRACK_RES_M fine: `shut` (x, y, r: the blocks of every unit, the water and the towns' rest), `woods` (the
    vehicles' blocks), `along_roads` (the opens along the roads, which the graphs keep: lanes()), each graph's ground
    as its refill leaves it (nothing narrower than twice TRACK_LEAST_M between blocks, but the lanes). Each track is the
    shortest way over ground infantry stand on, off every block of `shut` and the water by LANE_M + LANE_WATER_M
    (`water_m` as lanes'), TRACK_TOWN_M off the towns (`towns`: town_discs'), from TRACK_DEEP_M inside the piece to
    TRACK_DEEP_M inside the rest itself (not to another piece a track reached: a track is the graph's ground only
    where it grows from ground the graph has)."""
    t0 = time.time()
    res = TRACK_RES_M * C.M
    shape = (math.ceil(C.MAP_H / res), math.ceil(C.MAP_W / res))
    hard = _disc_raster(shut, shape, res)
    k = int(round(TRACK_LEAST_M / TRACK_RES_M))
    disk = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k
    inf = ndimage.binary_opening(~hard, disk)
    veh = ndimage.binary_opening(~hard & ~_disc_raster(woods, shape, res), disk)
    veh |= _disc_raster(along_roads, shape, res) & ~hard
    # a town's disc is no way through for vehicles: its local map takes the main graph's ground there, and ground
    # reached only through it is cut off once the towns are laid (north of Oslo, 573 circles, check 2026-12-09)
    # (grown by TOWN_RING_LOST_M: the main graph's refill round a disc loses much of the ground just outside it)
    veh &= ~_disc_raster([(x, y, r + TOWN_RING_LOST_M * C.M) for x, y, r, _k in towns], shape, res)
    ys, xs =(np.arange(shape[0]) + 0.5) * res, (np.arange(shape[1]) + 0.5) * res
    off = int(math.ceil((LANE_M + LANE_WATER_M) / TRACK_RES_M))
    way = ~ndimage.binary_dilation(hard, np.hypot(*np.mgrid[-off:off + 1, -off:off + 1]) <= off)
    way &= water_m(*np.meshgrid(xs, ys)) >= LANE_M + LANE_WATER_M
    way &= ~_disc_raster([(x, y, r + TRACK_TOWN_M * C.M) for x, y, r, _k in towns], shape, res)
    lab_i, _n = ndimage.label(inf)
    on_foot = lab_i == 1 + int(np.argmax(np.bincount(lab_i.ravel())[1:]))
    lab, n = ndimage.label(veh)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    main = lab == int(np.argmax(sizes))
    deep_px = TRACK_DEEP_M / TRACK_RES_M
    target = main & way & (ndimage.distance_transform_edt(main) >= deep_px)
    least_px = TRACK_MIN_HA * 1e4 / TRACK_RES_M ** 2
    out, joined, length = [], 0, 0.0
    eight = np.ones((3, 3), bool)
    for p in np.argsort(-sizes):
        if sizes[p] < least_px:
            break
        piece = lab == p
        if main[piece].any() or on_foot[piece].mean() < 0.5:
            continue
        depth = ndimage.distance_transform_edt(piece)
        start = piece & way & (depth >= min(deep_px, float(depth.max())))
        if not start.any():
            continue
        # out from deep in the piece, over the ground infantry stand on, step by step, to deep in the rest
        dist = np.full(shape, -1, np.int32)
        dist[start] = 0
        front, step, hit = start, 0, None
        while front.any():
            step += 1
            front = ndimage.binary_dilation(front, eight) & way & (dist < 0)
            dist[front] = step
            met = front & target
            if met.any():
                hit = tuple(int(v) for v in np.argwhere(met)[0])
                break
        if hit is None:
            continue
        path = [hit]
        while dist[path[-1]] > 0:   # back down the steps to the piece
            r0, c0 = path[-1]
            near = [(r0 + a, c0 + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                    if 0 <= r0 + a < shape[0] and 0 <= c0 + b < shape[1] and dist[r0 + a, c0 + b] == dist[r0, c0] - 1]
            path.append(min(near, key=lambda q: abs(q[0] - r0) + abs(q[1] - c0)))
        line = np.asarray([((c + 0.5) * res, (r + 0.5) * res) for r, c in path])
        pts = along(line, LANE_STEP_M * C.M) if len(line) > 1 else line
        out += [(round(float(x), 1), round(float(y), 1), LANE_M * C.M) for x, y in pts]
        length += float(np.hypot(*np.diff(line, axis=0).T).sum()) / C.M if len(line) > 1 else 0.0
        joined += 1
    log(f"woods: {joined} piece(s) of ground the woods cut off from the rest for vehicles joined to it by tracks "
        f"({length:,.0f} m, {len(out)} opens; {time.time() - t0:.0f} s)")
    return out


def tile_roads(plan: HP.Plan, tiles: dict) -> list[np.ndarray]:
    """Every road tile's road (its own lines: hexplan.road_lines' rule, but every hex's, on the network or not), on
    the map."""
    out = []
    for _k, hx in sorted(plan.hexes.items()):
        t = tiles.get(hx.tile) if hx.tile is not None else None
        for ln in (t.roads if t is not None else ()):
            p = np.asarray(ln, float)
            x, y = from_local(p[:, 0], p[:, 1], hx.x, hx.y, hx.turn % 360)
            out.append(np.stack([x, y], axis=1))
    return out


def along(line: np.ndarray, step: float) -> np.ndarray:
    """Points `step` (map units) apart at most along a polyline, its ends included."""
    line = np.asarray(line, float)
    pts = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, math.ceil(math.hypot(*(b - a)) / step))
        pts.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(pts)


SPOT_CLEAR_M = 60.0              # no whole hex closed (hex_blocks) this near an HQ, a depot or a bridge's approach
HEX_TOWN_CLEAR_M = 250.0         # ... or this near a town's owner disc (at 100 m the ground past Oslo was left with
#                                  no way to it but through the town, check 2026-12-09)
HEX_EDGE_CLEAR_M = 300.0         # ... or this near the map's edge: the graphs' ground past the edge, cut off behind a
#                                  closed edge hex, was reached only through Oslo (573 circles, check 2026-12-09)


def hex_blocks(plan: HP.Plan, pick, towns: list = (), spots: list = ()) -> list[tuple[float, float, float]]:
    """One disc over each hex `pick(hx)` chooses, its corners included (HEX_RC + 1 m: a ridge one hex wide closes;
    inscribed discs would leave every edge open but its middle), but none within WOOD_TOWN_CLEAR_M of a town's owner
    disc (`towns`: town_discs, HEX_TOWN_CLEAR_M) or SPOT_CLEAR_M of a spot (`spots`: (x, y), HQs, depots, bridge approaches). Used for
    the mountains' rock (closed to vehicles: tanks cross a mountain range on its roads, playtest 2026-12-09; closed to
    infantry too it walled Italy off) and the
    woods no D-Day tile covers (closed to vehicles like D-Day's forests: tanks hid in them, playtest 2026-12-09)."""
    r = T.HEX_RC + C.M
    edge = HEX_EDGE_CLEAR_M * C.M
    out = [(round(hx.x, 1), round(hx.y, 1), round(r, 1)) for _k, hx in sorted(plan.hexes.items())
           if hx.town is None and min(hx.x, hx.y, C.MAP_W - hx.x, C.MAP_H - hx.y) >= edge and pick(hx)]
    if out and (towns or spots):
        b = np.asarray(out)
        clear = np.ones(len(b), bool)
        for x, y, tr, _k in towns:
            clear &= np.hypot(b[:, 0] - x, b[:, 1] - y) >= tr + r + HEX_TOWN_CLEAR_M * C.M
        for x, y in spots:
            clear &= np.hypot(b[:, 0] - x, b[:, 1] - y) >= r + SPOT_CLEAR_M * C.M
        out = [z for z, ok in zip(out, clear) if ok]
    return out


def lanes(lines: list, blocks: list, water_m, radius_m: float = LANE_M, step_m: float = LANE_STEP_M,
          near_m: float = LANE_NEAR_M) -> list[tuple[float, float, float]]:
    """Opens (x, y, r map units: `radius_m`, `step_m` apart) along the roads `lines` wherever a block of `blocks`
    comes within `near_m` of the road: the roads through the woods kept drivable. None within LANE_WATER_M of the
    water (`water_m(x, y)`: game metres from the nearest water at each point, arrays). `lines` may hold a road twice
    (a tile's own line and the map's, joined across the hexes and simpler: the one units' crossings follow), and
    places within half a step of each other are opened once."""
    from scipy.spatial import cKDTree
    if not len(blocks) or not lines:
        return []
    b = np.asarray(blocks, float)
    tree = cKDTree(b[:, :2])
    rmax = float(b[:, 2].max())
    r = radius_m * C.M
    reach = near_m * C.M
    pts = np.concatenate([along(ln, step_m * C.M) for ln in lines])
    snap = step_m * C.M / 2
    pts = np.unique(np.round(pts / snap).astype(np.int64), axis=0) * snap   # (roads meeting or running together: once)
    keep = []
    for p, near in zip(pts, tree.query_ball_point(pts, rmax + reach)):
        if near and np.any(np.hypot(*(b[near, :2] - p).T) < b[near, 2] + reach):
            keep.append(p)
    if not keep:
        return []
    keep = np.asarray(keep, float)
    keep = keep[water_m(keep[:, 0], keep[:, 1]) >= radius_m + LANE_WATER_M]
    return [(round(float(x), 1), round(float(y), 1), r) for x, y in keep]


# --- (b) towns: local maps --------------------------------------------------------------------------------------------
TOWN_RIM_M = 20.0                # an owner's disc reaches this far past its town hexes' corners: open ground all round
#                                  where its local map links to the main graph (an owner of the hex's own size had
#                                  houses all round its rim and no way in: 9 single-hex towns, research 2026-11-07)
TOWN_RIM_LEAST_M = 6.0           # ... less where it must (another disc, a bridge), but never less than this
OWNER_MOST_M = 460.0             # the largest owner disc: a whole D-Day town cluster (2, 27, 11, 3) takes 449 m. The
#                                  game's own go up to 758 m (M07_Allemagne; D-Day's 314 m: nav.SHIPPED_LOCAL_RADIUS),
#                                  but two towns in one disc held 1,304 and 1,767 circles, past the most a local map of
#                                  the game's own holds (1,302, nav.SHIPPED_LOCAL_CIRCLES: offline check, 2026-11-08)
OWNER_GAP_M = 1.23               # discs at least a STEP apart
BRIDGE_CLEAR_M = 80.0            # ... and this far from every bridge's deck (the build lays each bridge's own local map
#                                  and its approaches there: no shipped bridge is nearer a town's owner)
APPROACH_CLEAR_M = 60.0          # ... and this far from a bridge's way off its deck (APPROACH_M along its road): a
#                                  local map takes the main circles whose middles are in its disc and fills the ground
#                                  round it back with movement_least (40 m) only, which a river bank has no room for
#                                  (of the ground 15 m round the discs 75 % kept, 30 m 86 %, 80 m 97 %: Amsterdam's
#                                  bridge 37-78 m from its disc kept no ground within 62 m, offline check 2026-11-08)
LOCAL_LEAST_M = 1.23             # a local map's refill down to circles this small (a STEP: D-Day's smallest)
TOWN_CLOSE_M = 1.0               # the town closure closed by this first (gaps and holes of a sample or two: their
#                                  circles were never reached); measured on one town of each kind, 2026-11-08: the
#                                  walkable share 1.5-3.5 points under D-Day's, 97 % of the samples alike, 99 % of the
#                                  buildings closed (grown discs, or wider closing, lost 5-9 points and a street's
#                                  middle)
TOWN_DISC_MIN_M = 1.0            # ... and cut into discs this wide at least
RIM_OPEN_M = 8.0                 # no town closure this near a disc's edge: the main circles round it reach 2 STEP into
#                                  it, and the local map links to them only where it has ground there (a disc made
#                                  smaller by a bridge, an HQ or another town cut through Warsaw's, Pristina's, Madrid's
#                                  houses: "no way in", 2026-11-08); a ring this wide gets circles of 2 STEP that link


@dataclass
class LocalMap:
    """A [[local_map]] table: the owner disc (map units, on nav.STEP), which graph(s), its blocks and opens."""
    x: float
    y: float
    radius: float
    units: str
    least: float = LOCAL_LEAST_M
    blocks: list = field(default_factory=list)
    opens: list = field(default_factory=list)
    hexes: tuple = ()            # the town hexes it serves (not written)


def _enclosing(pts: np.ndarray) -> tuple[float, float, float]:
    """The smallest circle holding every point (a few dozen: every pair's and every triple's circle tried)."""
    best = None
    n = len(pts)

    def holds(cx, cy, r):
        return bool(np.all(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) <= r * (1 + 1e-9) + 1e-6))
    for i in range(n):
        for j in range(i + 1, n):
            cx, cy = (pts[i] + pts[j]) / 2
            r = math.hypot(*(pts[i] - pts[j])) / 2
            if (best is None or r < best[2]) and holds(cx, cy, r):
                best = (float(cx), float(cy), r)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                (ax, ay), (bx, by), (qx, qy) = pts[i], pts[j], pts[k]
                d = 2 * (ax * (by - qy) + bx * (qy - ay) + qx * (ay - by))
                if abs(d) < 1e-9:
                    continue
                a2, b2, q2 = ax * ax + ay * ay, bx * bx + by * by, qx * qx + qy * qy
                ux = (a2 * (by - qy) + b2 * (qy - ay) + q2 * (ay - by)) / d
                uy = (a2 * (qx - bx) + b2 * (ax - qx) + q2 * (bx - ax)) / d
                r = math.hypot(ax - ux, ay - uy)
                if (best is None or r < best[2]) and holds(ux, uy, r):
                    best = (float(ux), float(uy), r)
    return best


def _corners(plan: HP.Plan, keys) -> np.ndarray:
    """Every corner of the hexes `keys` (map units)."""
    return np.asarray([c for k in keys for c in T.corners(plan.hexes[k].x, plan.hexes[k].y)], float)


def _touching(keys: set) -> list[list]:
    """The hexes `keys` in groups of neighbours."""
    seen, groups = set(), []
    for k in sorted(keys):
        if k in seen:
            continue
        grp, todo = [], [k]
        seen.add(k)
        while todo:
            a = todo.pop()
            grp.append(a)
            for di, dj in T.NEIGHBOUR.values():
                b = (a[0] + di, a[1] + dj)
                if b in keys and b not in seen:
                    seen.add(b)
                    todo.append(b)
        groups.append(sorted(grp))
    return groups


def _fits(plan: HP.Plan, keys) -> bool:
    """Whether one owner holds the hexes' corners with its rim within OWNER_MOST_M."""
    return _enclosing(_corners(plan, keys))[2] + TOWN_RIM_M * C.M <= OWNER_MOST_M * C.M


def _split(plan: HP.Plan, g: list) -> list[list]:
    """A part one owner can't hold (_fits) in two across its longest spread, as often as it takes."""
    out, todo = [], [g]
    while todo:
        g = todo.pop()
        if _fits(plan, g) or len(g) == 1:
            out.append(g)
            continue
        xy = np.asarray([(plan.hexes[k].x, plan.hexes[k].y) for k in g])
        side = (xy - xy.mean(0)) @ np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]
        cut = float(np.median(side))
        a = [k for k, s in zip(g, side) if s <= cut]
        b = [k for k, s in zip(g, side) if s > cut]
        todo += [a, b] if a and b else [[k] for k in g]
    return out


def town_parts(plan: HP.Plan) -> list[list]:
    """The town hexes in groups, each one owner's: each town's hexes (a D-Day cluster's tiles need not touch: (2, 27,
    11, 3) leaves a hex between its 27 and the rest), two towns that touch one group where one owner holds both
    (OWNER_MOST_M), a group one can't hold split (_split). Fewer local maps than towns' parts: a shipped graph has 48
    at most (CompassRose; D-Day 44), and every one more is untried in the game."""
    parts = [sorted(keys) for _name, keys in sorted(plan.towns.items())]
    merged = True
    while merged:          # towns that touch: one owner where it holds them
        merged = False
        for a in range(len(parts)):
            for b in range(a + 1, len(parts)):
                touch = any((k[0] + di, k[1] + dj) in parts[b] for k in parts[a] for di, dj in T.NEIGHBOUR.values())
                if touch and _fits(plan, parts[a] + parts[b]):
                    parts[a] = sorted(parts[a] + parts.pop(b))
                    merged = True
                    break
            if merged:
                break
    return sorted(q for g in parts for q in _split(plan, g))


SHIFT_M = 60.0                   # a disc's middle moves up to this far off its hexes' smallest circle's where that
#                                  keeps more of them in it
SHIFT_STEP_M = 4.92              # ... tried this far apart (4 STEP)
HQ_CLEAR_M = 30.0                # an HQ's or a depot's spot this far outside every disc (they stand in the main graph)
TOWN_SAMPLE_M = 6.0              # a part's hexes sampled this far apart to weigh how much of them a disc holds
SPLIT_GAIN = 0.02                # a town takes a disc for each of its parts when that holds this share of its hexes
#                                  more than one disc (each local map more is one more than the game's own maps have)


def _hex_samples(plan: HP.Plan, keys, step_m: float = TOWN_SAMPLE_M) -> np.ndarray:
    """Points `step_m` apart over the hexes `keys` (map units)."""
    g, inside = hex_grid(step_m * C.M)
    gx, gy = np.meshgrid(g, g)
    gx, gy = gx[inside], gy[inside]
    return np.concatenate([np.stack([gx + plan.hexes[k].x, gy + plan.hexes[k].y], axis=1) for k in keys])


def _place(corners: np.ndarray, pts: np.ndarray, centre: tuple, obstacles: np.ndarray) -> tuple:
    """The disc (x, y, r on nav.STEP, the share of `pts` it holds, its reach past the farthest corner) holding the
    most of `pts`: its middle within SHIFT_M of `centre`, its radius the farthest corner and TOWN_RIM_M at most, as
    big as `obstacles` ((x, y, r): no disc within r of x, y) and the map's edges let it be."""
    from rusemod.nav import STEP
    s = round(SHIFT_STEP_M * C.M / STEP) * STEP
    k = int(SHIFT_M * C.M // s)
    off = np.arange(-k, k + 1) * s
    cx = round(centre[0] / STEP) * STEP + off
    cy = round(centre[1] / STEP) * STEP + off
    X, Y = np.meshgrid(cx, cy)
    X, Y = X.ravel(), Y.ravel()
    ok = np.hypot(X - centre[0], Y - centre[1]) <= SHIFT_M * C.M + s
    X, Y = X[ok], Y[ok]
    core = np.max(np.hypot(X[:, None] - corners[None, :, 0], Y[:, None] - corners[None, :, 1]), axis=1)
    most = np.minimum.reduce([core + TOWN_RIM_M * C.M, X - STEP, Y - STEP, C.MAP_W - X - STEP, C.MAP_H - Y - STEP,
                              np.full(X.shape, OWNER_MOST_M * C.M)])
    if len(obstacles):
        o = obstacles[np.hypot(obstacles[:, 0] - centre[0], obstacles[:, 1] - centre[1])
                      < obstacles[:, 2] + (OWNER_MOST_M + SHIFT_M) * C.M]
        if len(o):
            most = np.minimum(most, np.min(np.hypot(X[:, None] - o[None, :, 0], Y[:, None] - o[None, :, 1])
                                           - o[None, :, 2], axis=1))
    r = np.floor(np.maximum(most, 0.0) / STEP) * STEP
    held = np.zeros(len(X))
    for a in range(0, len(X), 64):   # (a few hundred middles against a few thousand points)
        d = np.hypot(X[a:a + 64, None] - pts[None, :, 0], Y[a:a + 64, None] - pts[None, :, 1])
        held[a:a + 64] = (d <= r[a:a + 64, None]).mean(axis=1)
    rim = r - core
    # the most held, then the rim (all within a STEP of TOWN_RIM_M alike: the radius is floored to the STEP), then
    # the nearest the hexes' own middle
    best = int(np.lexsort((np.hypot(X - centre[0], Y - centre[1]), -np.minimum(rim, TOWN_RIM_M * C.M - STEP),
                           -np.round(held, 3)))[0])
    return float(X[best]), float(Y[best]), float(r[best]), float(held[best]), float(rim[best])


def _lay(plan: HP.Plan, parts: list, hard: np.ndarray) -> list[list]:
    """Each part's disc [x, y, r, share held, rim] (_place) clear of `hard` ((x, y, r)), OWNER_GAP_M apart: two discs
    too near share the room between them by their sizes, then each is placed again round the rest."""
    from rusemod.nav import STEP
    corners = [_corners(plan, g) for g in parts]
    pts = [_hex_samples(plan, g) for g in parts]
    centre = [_enclosing(c)[:2] for c in corners]
    discs = [list(_place(c, p, m, hard)) for c, p, m in zip(corners, pts, centre)]
    gap = OWNER_GAP_M * C.M
    for _round in range(4):
        moved = set()
        for a in range(len(discs)):
            for b in range(a + 1, len(discs)):
                xa, ya, ra = discs[a][:3]
                xb, yb, rb = discs[b][:3]
                room = math.hypot(xa - xb, ya - yb) - gap
                if ra + rb > room:
                    discs[a][2] = math.floor(room * ra / (ra + rb) / STEP) * STEP
                    discs[b][2] = math.floor(room * rb / (ra + rb) / STEP) * STEP
                    moved |= {a, b}
        if not moved:
            break
        for a in sorted(moved):
            others = np.asarray([(d[0], d[1], d[2] + gap) for b, d in enumerate(discs) if b != a])
            discs[a] = list(_place(corners[a], pts[a], centre[a], np.concatenate([hard, others])))
    return discs


def town_discs(plan: HP.Plan, decks: list, keep_out: list = (), approaches: list = (),
               log=print) -> list[tuple[float, float, float, list]]:
    """Each town part's owner disc (x, y, r map units, on nav.STEP; its hexes: town_parts): round its hexes' corners
    and TOWN_RIM_M more, kept BRIDGE_CLEAR_M from every bridge's deck (`decks`: points on the roads over a river,
    hexdress.crossings), APPROACH_CLEAR_M from the ways off them (`approaches`: points, bridge_ends'), HQ_CLEAR_M
    from the HQs and depots (`keep_out`: points), OWNER_GAP_M from the other discs
    and inside the map; where that leaves it short, moved and made smaller to hold as much of its hexes as it can
    (_lay). A town one disc can't hold all of then takes one for each of its hexes that touch, as D-Day lays its own
    towns, where that holds more of the towns. Those that hold less than their hexes are said (town_rest closes the
    rest in the main graph)."""
    hard = np.concatenate([np.column_stack([np.asarray(pts, float).reshape(-1, 2),
                                            np.full(len(pts), clear * C.M)]).reshape(-1, 3)
                           for pts, clear in ((decks, BRIDGE_CLEAR_M), (approaches, APPROACH_CLEAR_M),
                                              (keep_out, HQ_CLEAR_M))])
    parts = town_parts(plan)
    discs = _lay(plan, parts, hard)
    short = [n for n, d in enumerate(discs) if d[3] < 1.0 and len(_touching(set(parts[n]))) > 1]
    if short:
        pieces = {n: [q for t in _touching(set(parts[n])) for q in _split(plan, t)] for n in short}
        parts2 = [g for n, g in enumerate(parts) if n not in short] + [q for n in short for q in pieces[n]]
        discs2 = dict(zip(map(tuple, parts2), _lay(plan, parts2, hard)))
        split = [n for n in short   # (the town hexes held, each its disc's share: SPLIT_GAIN more of them)
                 if sum(discs2[tuple(q)][3] * len(q) for q in pieces[n]) - discs[n][3] * len(parts[n])
                 >= SPLIT_GAIN * len(parts[n])]
        if split:
            parts = [g for n, g in enumerate(parts) if n not in split] + [q for n in split for q in pieces[n]]
            discs = _lay(plan, parts, hard)
    out, short = [], []
    for g, (x, y, r, held, rim) in zip(parts, discs):
        out.append((x, y, r, g))
        if held < 1.0 or rim < TOWN_RIM_LEAST_M * C.M:
            short.append(f"{plan.hexes[g[0]].town} ({len(g)} hex(es): {held:.0%} held, {rim / C.M:+.0f} m)")
    if short:
        log(f"towns: {len(short)} of {len(out)} owner discs hold less than their hexes and {TOWN_RIM_LEAST_M:.0f} m "
            f"round them: " + ", ".join(short))
    return out


def _tile_at(mask: np.ndarray, res_m: float, lx: np.ndarray, ly: np.ndarray, off: bool = False) -> np.ndarray:
    """A raster over a tile's hex in its own frame (hex_grid, `res_m` apart) at points of that frame (map units):
    the nearest sample; `off` past the raster."""
    step = res_m * C.M
    n = mask.shape[0]
    ix = np.rint((lx + T.HEX_RC) / step).astype(np.int64)
    iy = np.rint((ly + T.HEX_RC) / step).astype(np.int64)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    out = np.full(np.shape(lx), off)
    out[ok] = mask[iy[ok], ix[ok]]
    return out


def _walk_at(rec: dict, which: str, lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
    """A town tile's D-Day walkability (dday_samples, its graph `which`) at points of its own frame (map units): the
    nearest sample; open off the hex."""
    return _tile_at(rec[which] | ~rec["inside"], rec["res"], lx, ly, True)


TOWN_LANE_M = 4.5                # the town tiles' own road lines kept open this far to either side, in both graphs:
#                                  D-Day's lines run on its closed ground on 3-6 % of their length (tiles 2, 4, 17),
#                                  and a narrow street's middle fell to the refill's 2.5 m grid, its circles linked to
#                                  nothing (a street cut off and dropped: half of tile 11's main road at Kharkiv); a
#                                  band this wide gets circles of up to 2 STEP all along it, which link


def street_band(tile, rec: dict) -> np.ndarray:
    """The samples of a town tile's raster (dday_samples) within TOWN_LANE_M of its own road lines ([y, x])."""
    step = rec["res"] * C.M
    n = rec["inside"].shape[0]
    mark = np.zeros((n, n), bool)
    for ln in tile.roads:
        p = along(np.asarray(ln, float), step / 2)
        ix = np.clip(np.rint((p[:, 0] + T.HEX_RC) / step).astype(np.int64), 0, n - 1)
        iy = np.clip(np.rint((p[:, 1] + T.HEX_RC) / step).astype(np.int64), 0, n - 1)
        mark[iy, ix] = True
    if not mark.any():
        return mark
    return ndimage.distance_transform_edt(~mark) * rec["res"] <= TOWN_LANE_M


TOWN_OPEN_STEP_M = 3.0           # the opens along the map's roads in a town's local map this far apart
TOWN_OPEN_M = 6.0                # ... each this wide, a little more than the band the houses keep off (TOWN_LANE_M):
#                                  the build grows them in from the ground the town keeps, and at TOWN_LANE_M the new
#                                  circles at a street's ends met the old by less than a STEP and went (66 m of a
#                                  street in its town left with no ground, 24 m of Madrid's; at 6 m none, 2026-11-08)


def local_maps(plan: HP.Plan, tiles: dict, samples: dict, discs: list, log=print, water=None,
               roads=(), near_river=None) -> list[LocalMap]:
    """The towns' [[local_map]] tables, one a disc of `discs` (town_discs) and graph, or one for both where both
    graphs' are the same: inside the disc (a raster TOWN_RES_M apart), on a town hex, the ground D-Day's own
    walkability under its tile closes (dday_samples, laid with the hex's turn), and anywhere in it the sea and the
    lakes (`water(x, y)`: whether each point is water units keep off, arrays), cut into discs (disc_cover,
    TOWN_CLOSE_M, TOWN_DISC_MIN_M), but along its road lines (street_band) and within TOWN_LANE_M of the map's own
    roads (`roads`: roads.toml's lines, map units); and those roads opened again, TOWN_OPEN_M wide every
    TOWN_OPEN_STEP_M, but by a river (`near_river(x, y)`, arrays: the bridges' decks are the build's, and an open
    there gave the river under them back). The rest of the disc is the ground the file's own blocks and opens left
    there (the build starts each local map from it: nav.apply_blocks, so the rivers stay closed, and the woods for
    vehicles with the lanes through them). The sea is closed here because the file's sea blocks leave a strip of it
    open along the coast (seablocks.SURF_M and the smoothing: 60 m and more), where a coastal town's units walked out
    onto the water; a local map has 16-bit counts of its own to follow the coast with. The map's roads are kept open
    as well as the tiles' own: they are what the roads' crossings follow (roadnet.apply_roads), joined across the
    hexes and simpler than the tiles' lines, and where one ran over a house the town's own ground broke in two there
    and the smaller part went (no way in reached it: a road cut inside its town, 2026-11-08). Their opens join the
    road's ground up again: the local map's refill covers a street with circles that need not overlap enough to link
    (Madrid's road 198: two neighbours 0.6 m into each other, 130 m of it a piece of its own, dropped), and the build
    grows a local map's opens in again from the ground it keeps (nav._town_map)."""
    t0 = time.time()
    bands = {t: street_band(tiles[t], rec) for t, rec in samples["town"].items() if t in tiles}
    on_road = (np.concatenate([along(np.asarray(ln, float), TOWN_RES_M * C.M / 2) for ln in roads])
               if len(roads) else np.zeros((0, 2)))
    table = HexTable(plan)
    is_town = np.array([hx.town is not None for hx in table.hexes])
    out = []
    res = TOWN_RES_M * C.M
    for x, y, r, keys in discs:
        n = int(math.ceil(r / res)) + 1
        ax = x + np.arange(-n, n + 1) * res
        ay = y + np.arange(-n, n + 1) * res
        X, Y = np.meshgrid(ax, ay)
        k = table.of(*sites(X, Y))
        inside = np.hypot(X - x, Y - y) < r
        on = inside & (k >= 0) & is_town[np.maximum(k, 0)]   # (the town hexes in it)
        shut = {"inf": np.zeros(X.shape, bool), "veh": np.zeros(X.shape, bool)}
        for h in np.unique(k[on]):
            hx = table.hexes[h]
            rec = samples["town"].get(hx.tile)
            if rec is None:
                continue
            here = on & (k == h)
            c, s = _rot(-(hx.turn % 360))
            dx, dy = X[here] - hx.x, Y[here] - hx.y
            lx, ly = c * dx - s * dy, s * dx + c * dy
            street = _tile_at(bands[hx.tile], rec["res"], lx, ly)
            for which in shut:
                shut[which][here] = ~_walk_at(rec, which, lx, ly) & ~street
        wet = water(X, Y) & inside if water is not None else np.zeros(X.shape, bool)
        mark = np.zeros(X.shape, bool)   # (the map's roads in the disc, then the band along them)
        rd = on_road[np.hypot(on_road[:, 0] - x, on_road[:, 1] - y) < r]
        opens = []
        if len(rd):
            pts = rd[::max(1, int(round(TOWN_OPEN_STEP_M / (TOWN_RES_M / 2))))]   # (on_road: half a sample apart)
            if near_river is not None:
                pts = pts[~near_river(pts[:, 0], pts[:, 1])]
            opens = [(round(float(a), 1), round(float(b), 1), TOWN_OPEN_M * C.M) for a, b in pts]
            mark[np.rint((rd[:, 1] - ay[0]) / res).astype(np.int64),
                 np.rint((rd[:, 0] - ax[0]) / res).astype(np.int64)] = True
            mark = ndimage.distance_transform_edt(~mark) * TOWN_RES_M <= TOWN_LANE_M
        for which in shut:
            shut[which] = (shut[which] | wet) & ~mark
        made = {}
        kk = max(1, int(round(TOWN_CLOSE_M / TOWN_RES_M)))
        disk = np.hypot(*np.mgrid[-kk:kk + 1, -kk:kk + 1]) <= kk
        on = (on | wet) & (np.hypot(X - x, Y - y) < r - RIM_OPEN_M * C.M)
        for which, units in (("inf", "infantry"), ("veh", "vehicles")):
            closed = ndimage.binary_closing(shut[which], disk) & on
            blocks = raster_discs(disc_cover(closed, TOWN_DISC_MIN_M / TOWN_RES_M), res, float(ax[0]), float(ay[0]))
            made[units] = ([(round(bx, 1), round(by, 1), round(br, 1)) for bx, by, br in blocks], opens)
        if made["infantry"] == made["vehicles"]:
            made = {"all": made["infantry"]}
        for units, (blocks, opens) in made.items():
            out.append(LocalMap(float(x), float(y), float(r), units, LOCAL_LEAST_M, blocks, opens, tuple(keys)))
    radii = [d[2] / C.M for d in discs] or [0.0]
    log(f"towns: {len(discs)} owner discs ({min(radii):.0f}-{max(radii):.0f} m), "
        f"{len(out)} local maps ({sum(1 for m in out if m.units == 'all')} for both graphs), "
        f"{sum(len(m.blocks) for m in out):,} blocks and {sum(len(m.opens) for m in out):,} opens along the roads "
        f"in them ({time.time() - t0:.0f} s)")
    return out


REST_GAP_M = 5.0                 # town_rest's blocks keep this clear of every disc: one reaching into a disc took its
#                                  rim's ground (the local map starts from the file's blocks there: its first circle
#                                  shrank off them, and what it gave up was too thin to link), and the main circles
#                                  round the rim need ground there to come in by (Warsaw, Madrid, Pristina, Tirana,
#                                  Damascus, Amman: "no way in", 2026-11-08)


def town_rest(plan: HP.Plan, tiles: dict, samples: dict, discs: list, water_m, roads=()) -> tuple[list, list]:
    """The town hexes' ground no owner disc holds (a bridge, an HQ or a depot, or another town too near: town_discs)
    closed in the main graph instead, both graphs ([[block]] units "all"): D-Day's closure there (either graph's)
    but its road lines (street_band) and REST_GAP_M round the discs, cut into discs; and lanes opened along every
    road those blocks come near (the tiles' own and the map's, `roads`; lanes: the main graph fills back no circle
    under movement_least, so the lanes are its streets there, the way to a bridge beside it included), but inside a
    disc. Coarser than a local map, but
    solid. ([(x, y, r)] blocks, [(x, y, r)] opens; map units.)"""
    blocks = []
    d = np.asarray([(x, y, r) for x, y, r, _k in discs], float).reshape(-1, 3)
    for _k, hx in sorted(plan.hexes.items()):
        rec = samples["town"].get(hx.tile) if hx.town is not None else None
        if rec is None:
            continue
        near = d[np.hypot(d[:, 0] - hx.x, d[:, 1] - hx.y) < d[:, 2] + T.HEX_RC]
        step = rec["res"] * C.M
        g, inside = hex_grid(step)
        gx, gy = np.meshgrid(g, g)
        X, Y = from_local(gx, gy, hx.x, hx.y, hx.turn % 360)
        held = np.zeros(X.shape, bool)
        for x, y, r in near:
            held |= np.hypot(X - x, Y - y) < r + REST_GAP_M * C.M
        shut = inside & ~held & ~(rec["inf"] & rec["veh"]) & ~street_band(tiles[hx.tile], rec)
        for cx, cy, r in raster_discs(disc_cover(shut, TOWN_DISC_MIN_M / rec["res"]), step, float(g[0]), float(g[0])):
            bx, by = from_local(cx, cy, hx.x, hx.y, hx.turn % 360)
            blocks.append((round(float(bx), 1), round(float(by), 1), round(r, 1)))
    opens = [z for z in lanes(tile_roads(plan, tiles) + list(roads), blocks, water_m)
             if not np.any(np.hypot(d[:, 0] - z[0], d[:, 1] - z[1]) < d[:, 2] - LANE_M * C.M)]
    return blocks, opens


def local_maps_toml(maps: list[LocalMap], header: str = "") -> str:
    """movement.toml's [[local_map]] tables (MOD_FORMAT §8), a block or an open a line."""
    lines = [f"# {line}" for line in header.splitlines()] + ([""] if header else [])
    for m in maps:
        lines += ["[[local_map]]", f"x = {m.x!r}", f"y = {m.y!r}", f"radius = {m.radius!r}", f'units = "{m.units}"',
                  f"least = {m.least!r}"]
        for key, zones in (("blocks", m.blocks), ("opens", m.opens)):
            if zones:
                lines += [f"{key} = ["] + [f"  [{x!r}, {y!r}, {r!r}]," for x, y, r in zones] + ["]"]
        lines.append("")
    return "\n".join(lines)


# --- (d) the check, on the engine's own movement code -----------------------------------------------------------------
APPROACH_M = 62.0                # a bridge's deck needs ground units use within this along its road past each end (the
#                                  build's bridges: nav.APPROACH)
SPOT_REACH_M = 15.0              # an HQ or a depot reachable when ground in the main piece lies this near its spot
ROAD_NEAR_M = 150.0              # the roads checked this near a town's rim, inside and out (where the towns' local maps
#                                  change the ground)
ROAD_GAP_M = 10.0                # ... a stretch longer than this units can't stand on is a road cut
ROAD_RIVER_M = 10.0              # ... but none this near a river past its half width (the bridges' decks: the build
#                                  lays them after the towns; their ends are checked on their own)


def bridge_ends(road_lines: list, rivers: list, near_m: float = 6.0, reach_m: float = APPROACH_M
                ) -> list[tuple[tuple, np.ndarray]]:
    """Each bridge's two deck ends (the roads over a river, as hexdress.crossings finds them, a run of points 2 m
    apart) with the road's points past each, out to `reach_m`: [((x, y) end, (n, 2) points)]."""
    from scipy.spatial import cKDTree
    if not rivers or not road_lines:
        return []
    rp = np.concatenate([rv.pts for rv in rivers])
    half = np.concatenate([np.full(len(rv.pts), rv.width_m / 2) for rv in rivers])
    tree = cKDTree(rp)
    out = []
    n_out = int(reach_m / 2.0)
    for ln in road_lines:
        p = along(np.asarray(ln, float), 2.0 * C.M)
        dist, i = tree.query(p)
        wet = dist < (half[i] + near_m) * C.M
        k = 0
        while k < len(p):
            if not wet[k]:
                k += 1
                continue
            e = k
            while e + 1 < len(p) and wet[e + 1]:
                e += 1
            if k > 0:
                out.append((tuple(p[k - 1]), p[max(0, k - 1 - n_out):k][::-1]))
            if e + 1 < len(p):
                out.append((tuple(p[e + 1]), p[e + 1:e + 2 + n_out]))
            k = e + 1
    return out


def _reaches(g, lab, main: int, x: float, y: float) -> bool:
    """Whether units of graph `g` stand at (x, y) on its main piece (`lab`: Graph._labels' parts; `main`: the main
    part's label): inside an owner its local map decides (one piece, linked to its owner)."""
    c = g.find(x, y)
    if c is None or lab[c] != main:
        return False
    return c >= len(g.subs) or g.subs[c].find(x, y) is not None


def blocked_mapinfo(blocks: list, log=print) -> bytes:
    """D-Day's mapinfo.win grown to the map's cells (bigmap.grow_mapinfo, the map's movement pitch) with
    movement.toml's blocks and opens (`blocks`: nav.Block, in the file's order) applied as the build applies them
    (nav.apply_blocks, the map's movement_least): the movement the towns' local maps go into."""
    from rusemod import bigmap, nav
    t0 = time.time()
    win, _notes = bigmap.grow_mapinfo(dday_mapinfo(), C.CELLS[0], C.CELLS[1], C.MOVEMENT_PITCH_M)
    idle: list = []
    new, notes = nav.apply_blocks(lambda m: win if m.endswith("mapinfo.win") else None, C.PACK, blocks, idle,
                                  least=C.MOVEMENT_LEAST_M * C.M)
    log(f"check: {sum(1 for b in blocks if not b.open):,} blocks and {sum(1 for b in blocks if b.open):,} opens "
        f"applied ({time.time() - t0:.0f} s): " + "; ".join(notes) + f"; {len(idle)} open(s) opened nothing")
    return next(iter(new.values()))


def road_cuts(g, lab, main: int, road_lines: list, maps: list[LocalMap], rivers: list,
              ends: list = ()) -> list[tuple[float, tuple]]:
    """The stretches of `road_lines` within ROAD_NEAR_M of a town's rim (`maps`' discs) longer than ROAD_GAP_M where
    units of graph `g` can't stand on its main piece (_reaches; `lab`, `main` as there), none within ROAD_RIVER_M of
    one of `rivers` past its half width nor within APPROACH_M of a bridge's deck end (`ends`: bridge_ends'; the build
    lays each deck and its approach there after the towns, a road crossing a river aslant runs in its blocks for 50 to
    80 m): [(length game metres, (x, y) where it starts)], the longest first."""
    from scipy.spatial import cKDTree
    d = np.asarray(sorted({(m.x, m.y, m.radius) for m in maps}), float).reshape(-1, 3)
    if not len(d) or not road_lines:
        return []
    rp = np.concatenate([rv.pts for rv in rivers]) if rivers else np.full((1, 2), -1e12)
    half = np.concatenate([np.full(len(rv.pts), rv.width_m / 2) for rv in rivers]) if rivers else np.zeros(1)
    wet, towns = cKDTree(rp), cKDTree(d[:, :2])
    decks = cKDTree(np.asarray([e for e, _pts in ends], float).reshape(-1, 2)) if len(ends) else None
    rmax, near_u = float(d[:, 2].max()), ROAD_NEAR_M * C.M
    step = 2.0
    out = []
    for ln in road_lines:
        p = along(np.asarray(ln, float), step * C.M)
        edge = np.full(len(p), np.inf)
        for i, near in enumerate(towns.query_ball_point(p, rmax + near_u)):
            if near:
                edge[i] = float(np.min(np.abs(np.hypot(*(d[near, :2] - p[i]).T) - d[near, 2])))
        dist, k = wet.query(p)
        look = (edge <= near_u) & (dist >= (half[k] + ROAD_RIVER_M) * C.M)
        if decks is not None:
            look &= decks.query(p)[0] > APPROACH_M * C.M
        bad = np.zeros(len(p), bool)
        bad[look] = [not _reaches(g, lab, main, float(x), float(y)) for x, y in p[look]]
        run = 0
        for i in range(len(p) + 1):
            if i < len(p) and bad[i]:
                run += 1
                continue
            if run * step > ROAD_GAP_M:
                out.append((run * step, (round(float(p[i - run][0])), round(float(p[i - run][1])))))
            run = 0
    return sorted(out, reverse=True)


def check(blocks: list, maps: list[LocalMap], plan: HP.Plan, tiles: dict, samples: dict, spots: dict, ends: list,
          log=print, blocked: bytes | None = None, roads: list = (), rivers: list = ()) -> dict:
    """The mod's movement worked out offline on the engine's own code, as the build will (no game build): the
    movement with the file's blocks and opens (`blocked`: blocked_mapinfo's, worked out here when not given), then the
    towns' local maps per graph as apply_blocks lays them (nav._with_local_maps: Graph.add_local_maps, each local map
    started from the ground the file's blocks and opens left in its disc). Says each graph's circles, links and list
    entries (of 65,535) before and after the towns, its pieces and what was cut off, the local maps against the
    largest of the game's own (nav.SHIPPED_LOCAL_*); each town tile's walkable share against D-Day's under the same
    tile, the D-Day buildings closed, the towns' road lines open; whether every owner, the spots (`spots`: {what:
    [(x, y)]}, the HQs and depots) and every bridge end (`ends`: bridge_ends) with ground on its road within
    APPROACH_M are on each graph's main piece. Then, with `roads` (roadnet.Road, roads.toml's), the map's own road
    network taken out and these laid as the build lays them (roadnet.apply_roads: the roads given back their ground
    round the towns and the spots, the towns' ways in where a road comes over a rim, the crossings), and the roads
    near the towns checked (road_cuts; the bridges, laid by the build before the roads, left out with `rivers` and
    `ends`) and the spots at the points themselves, with each graph's counts then. Returns the numbers; "ok" says
    whether nothing was off the main piece, each graph is one piece, no road is cut and every spot stands on
    ground."""
    from rusemod import nav
    from ruse_mod_engine import sdb
    from . import dday
    t0 = time.time()
    least = C.MOVEMENT_LEAST_M * C.M
    win = blocked if blocked is not None else blocked_mapinfo(blocks, log)
    bufs = sdb.split_mapinfo(win)[1]
    laid = {}
    sc, descs = dday._read_game()
    bld = {}
    for t in {hx.tile for hx in plan.hexes.values() if hx.town is not None}:
        bld[t] = np.asarray([(m[3], m[7]) for s_, m in sc.walk(t) if (d := descs.get(sc.names[s_])) is not None
                             and d.group == "building" and not d.bridge], float).reshape(-1, 2)
    gs, inside = hex_grid(3.0 * C.M)
    gx, gy = np.meshgrid(gs, gs)
    gx, gy = gx[inside], gy[inside]
    most = (getattr(nav, "SHIPPED_LOCAL_CIRCLES", 0), getattr(nav, "SHIPPED_LOCAL_LINKS", 0))
    result = {}
    for k, which, key in ((1, "infantry", "inf"), (2, "vehicles", "veh")):
        t1 = time.time()
        g = nav.Graph.read(bufs[k])
        before = (len(g.circles) - 1, len(g.links), len(g.lists), len(g.parts()))
        towns = [nav.LocalMap(m.x, m.y, m.radius, m.units, max(nav.STEP, m.least * C.M), tuple(m.blocks),
                              tuple(m.opens)) for m in maps if m.units in (which, "all")]
        said = nav._with_local_maps(g, which, [b for b in blocks if k in nav.UNITS[b.units]], towns, least)
        g.to_bytes()
        lab, sizes = g._labels()
        main = max(sizes, key=lambda p: (sizes[p], -p))
        live = [sum(1 for c in s.circles[:-1] if c[2] > 0) for s in g.subs]
        links = [len(s.links) for s in g.subs]
        r = {"circles": len(g.circles) - 1, "links": len(g.links), "lists": len(g.lists), "pieces": len(sizes),
             "before": before, "local_maps": len(g.subs), "local_live": sum(live), "local_dead":
             sum(len(s.circles) - 1 for s in g.subs) - sum(live), "local_most": max(live), "links_most": max(links),
             "over_shipped": sum(1 for n, ln in zip(live, links) if n > most[0] or ln > most[1]),
             "owners_off": sum(1 for o in range(len(g.subs)) if lab[o] != main), "notes": said}
        log(f"check {which}: before the towns {before[0]:,} circles, {before[1]:,} links, {before[2]:,} list entries "
            f"({before[2] / 65535:.0%}), {before[3]} piece(s); with {len(g.subs)} local maps of {len(towns)} "
            f"({time.time() - t1:.0f} s) {r['circles']:,} circles, {r['links']:,} links, {r['lists']:,} list entries "
            f"({r['lists'] / 65535:.0%}), {r['pieces']} piece(s); local maps {min(live)}-{max(live)} live circles "
            f"({sum(live):,} in all, {r['local_dead']:,} emptied ones kept), {max(links):,} links at most, "
            f"{r['over_shipped']} past the game's own largest ({most[0]:,} circles, {most[1]:,} links); owners off "
            f"the main piece: {r['owners_off']}; " + "; ".join(said))
        # the towns as D-Day has them
        per_tile: dict = {}
        shut_b, n_b, road_ok, n_road = 0, 0, 0, 0
        for _key, hx in sorted(plan.hexes.items()):
            rec = samples["town"].get(hx.tile) if hx.town is not None else None
            if rec is None:
                continue
            X, Y = from_local(gx, gy, hx.x, hx.y, hx.turn % 360)
            w = np.fromiter((g.walkable(a, b) for a, b in zip(X, Y)), bool, len(X))
            per_tile.setdefault(hx.tile, []).append(w.mean())
            B = bld[hx.tile]
            Xb, Yb = from_local(B[:, 0], B[:, 1], hx.x, hx.y, hx.turn % 360)
            shut_b += sum(1 for a, b in zip(Xb, Yb) if not g.walkable(a, b))
            n_b += len(B)
            for ln in tiles[hx.tile].roads:
                p = along(np.asarray(ln, float), 2.0 * C.M)
                Xr, Yr = from_local(p[:, 0], p[:, 1], hx.x, hx.y, hx.turn % 360)
                road_ok += sum(1 for a, b in zip(Xr, Yr) if g.walkable(a, b))
                n_road += len(p)
        shares = {t: (float(np.mean(v)), float(_walk_at(samples["town"][t], key, gx, gy).mean()))
                  for t, v in sorted(per_tile.items())}
        r["tiles"] = shares
        r["buildings_closed"] = shut_b / max(n_b, 1)
        r["roads_open"] = road_ok / max(n_road, 1)
        log(f"check {which}: town tiles walkable (here / D-Day): "
            + ", ".join(f"{t} {a:.0%}/{b:.0%}" for t, (a, b) in shares.items())
            + f"; D-Day's buildings closed {r['buildings_closed']:.1%}; the towns' road lines open "
            f"{r['roads_open']:.1%}")
        # reachable on the main piece
        off = {}
        for what, pts in spots.items():
            bad = []
            for x, y in pts:
                ring = np.arange(-SPOT_REACH_M, SPOT_REACH_M + 1, 3.0)
                near = [(x + dx * C.M, y + dy * C.M) for dx in ring for dy in ring
                        if dx * dx + dy * dy <= SPOT_REACH_M ** 2]
                if not any(_reaches(g, lab, main, a, b) for a, b in [(x, y)] + near):
                    bad.append((round(x), round(y)))
            off[what] = bad
        bad_ends = [tuple(map(round, e)) for e, pts in ends if not any(_reaches(g, lab, main, a, b) for a, b in pts)]
        off["bridge ends"] = bad_ends
        r["off"] = off
        log(f"check {which}: off the main piece: " + ", ".join(f"{what} {len(v)} of {len(spots.get(what, ends))}"
                                                              + (f" {v[:6]}" if v else "") for what, v in off.items()))
        result[which] = r
        laid[k] = g.to_bytes()
    ok = all(r["owners_off"] == 0 and not any(r["off"].values()) for r in result.values())
    if roads:
        # the roads, as the build lays them after the towns (and the bridges, not laid here)
        from rusemod.roadnet import apply_roads, take_out_roads
        t1 = time.time()
        towns = [nav.LocalMap(m.x, m.y, m.radius, m.units, max(nav.STEP, m.least * C.M), tuple(m.blocks),
                              tuple(m.opens)) for m in maps]
        bare, _notes = take_out_roads(nav.replace_buffers(win, laid))
        new, notes = apply_roads(lambda _m: bare, C.PACK, list(roads), nav.lasting_closings(blocks), towns=towns,
                                 closed=nav.closing(blocks), spots=[p for pts in spots.values() for p in pts])
        bufs = sdb.split_mapinfo(next(iter(new.values())))[1]
        missed = sum(1 for n in notes if "with no way in there" in n)
        log(f"check: the roads laid ({time.time() - t1:.0f} s): "
            + "; ".join(n for n in notes if "way(s) into the towns" in n or "given back the ground" in n) + f"; {missed} road(s) into a town with no "
            f"way in")
        for k, which in ((1, "infantry"), (2, "vehicles")):
            g = nav.Graph.read(bufs[k])
            lab, sizes = g._labels()
            main = max(sizes, key=lambda p: (sizes[p], -p))
            cuts = road_cuts(g, lab, main, [r.points for r in roads], maps, rivers, ends)
            result[which]["road_cuts"] = cuts
            result[which]["laid"] = (len(g.circles) - 1, len(g.links), len(g.lists), len(sizes))
            # (the build refuses a starting point on no ground at the point itself, the infantry's graph: Berlin's HQ
            # stood 30 m off its town's disc on ground the towns' refill had left out, 2026-11-08)
            bare_spots = {what: [(round(x), round(y)) for x, y in pts if not _reaches(g, lab, main, x, y)]
                          for what, pts in spots.items()}
            result[which]["spots_bare"] = bare_spots
            ok = ok and not cuts and len(sizes) == 1 and not any(bare_spots.values())
            log(f"check {which}: with the roads, spots on no ground of the main piece at the spot itself: "
                + ", ".join(f"{what} {len(v)} of {len(spots[what])}" + (f" {v[:6]}" if v else "")
                            for what, v in bare_spots.items()))
            log(f"check {which}: with the roads {len(g.circles) - 1:,} circles, {len(g.links):,} links, "
                f"{len(g.lists):,} list entries ({len(g.lists) / 65535:.0%}), {len(sizes)} piece(s); roads within "
                f"{ROAD_NEAR_M:.0f} m of a town's rim cut (units can't stand on them for more than "
                f"{ROAD_GAP_M:.0f} m): "
                f"{len(cuts)}, {sum(c[0] for c in cuts):,.0f} m" + (f"; the longest {cuts[:8]}" if cuts else ""))
    result["ok"] = ok
    log(f"check: done ({time.time() - t0:.0f} s): " + ("all well" if ok else "NOT WELL (see above)"))
    return result
