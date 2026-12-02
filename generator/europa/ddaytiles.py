"""D-Day's own hex landscape tiles, read from the owned game: what the Europe map (v2) is dressed with.

D-Day (M04_Cotentin) is built of hexagonal tiles (research 2026-11-07, docs/v2-design.md): blocks of its scenery
placed by the top block on an exact hex grid, turned in 60 degree steps. Each tile holds its own hedges, trees,
grass, stones, stickers and, on 58 of the 81 single hexes, a piece of asphalt road that leaves the hex through the
middle of one or more of its edges, so the tiles fit together like puzzle pieces.

The lattice (map units): centres = ORIGIN + i * BI + j * BJ; edge e of a hex has its outward normal at 30 + 60 e
degrees (x east, y south, degrees from east toward south), so its neighbour across edge e is at NEIGHBOUR[e].
A tile placed turned by t degrees (a multiple of 60) has its own edge e on the world's edge (e + t / 60) % 6.

What a tile may be used for (the code review of 2026-11-07):
  - its picture (`best`, the place D-Day draws it best) must lie wholly on D-Day's own 12 x 8 cells: beyond them
    the grown map holds only copies of D-Day's middle cell. Where it doesn't, best is None and the tile is never
    laid (tile 88: its one place lies 61 m past D-Day's south edge);
  - D-Day must lay it on the lattice in 60 degree steps (`on_lattice`): tiles 100 and 188 are hexes whose own
    edges face 0 + 60 e, laid by D-Day only at 150 and 330 degrees, so laid here in 60 degree steps they stand
    30 degrees off the lattice. `usable` says both;
  - `wet`: the share of its picture's hex under D-Day's water. The road tiles where D-Day's roads cross its rivers
    hold a river bed, which stamped onto dry land is a dark strip with no water. A wet tile is a road tile only for
    a set of road edges no dry one has (wet_only_sets), and never one of a class's tiles (dry_pool);
  - `roads`: its road's centre line, found along the stickers D-Day draws the road with (ASPHALT, and the middle
    between the verges, VERGE). Where they reach no edge (a straight line instead: road_src "fallback"), a line
    strays more than ROAD_OFF_M from D-Day's own road in the tile (its road pieces) or something standing up is
    within TALL_ROAD_M of it, units and supply trucks would drive through hedges and houses: `bad_road`, and the
    tile is no road tile. A town tile keeps its lines; `bad_lines` says which are bad. (The research's road edges
    came from the asphalt stickers and their verges, but D-Day lines its rivers' banks with the verge sticker too:
    tiles 88, 89, 100, 121-125, 155 and 156 hold a river and no road at all, and the 4-road tiles a road and a
    river. Their lines find no road to some edge: bad_road.)

Everything is cached in build/dday_hextiles.json (the D-Day scenery walk takes a few seconds; a cache written by an
older version of this file is read again from the game).
"""
from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field

import numpy as np

from . import config as C

HEX_A = 58976.1                    # map units between neighbouring centres (226.8 m)
HEX_R = HEX_A / 2.0                # inradius: centre to the middle of an edge (113.4 m)
HEX_RC = HEX_R / math.cos(math.radians(30))   # circumradius: centre to a corner (131.0 m)
ORIGIN = (5005.3, -16583.9)
BI = (0.0, HEX_A)                  # the neighbour across edge 1 (90 degrees: south)
BJ = (HEX_A * math.sqrt(3) / 2, HEX_A / 2)   # the neighbour across edge 0 (30 degrees), exactly 2 r along it
NEIGHBOUR = {0: (0, 1), 1: (1, 0), 2: (1, -1), 3: (0, -1), 4: (-1, 0), 5: (-1, 1)}   # edge -> (di, dj)
CACHE = C.BUILD / "dday_hextiles.json"
CACHE_VERSION = 2                  # (2: wet, on_lattice, road_src, road_tall, road_off, bad_lines, bad_road)
DATA = C.DATA / "dday"

# the research's tile classes (docs/v2-design.md), by D-Day block index
FARM = (72, 73, 84, 71, 120, 83, 86)
FOREST = (79, 119, 150, 151, 206, 205, 153, 81, 152)
MARSH = (77, 148, 76, 75, 147)       # (185 left out, review 2026-11-07: its picture holds a D-Day river bed)
CLUMPS = {"meadow": (990, 416, 415, 309, 300), "sand": (327,), "earth": (694,)}
WOOD_PATCHES = (131, 132, 133)       # D-Day's own small woods: ~80 x 65 m, 75-93 trees and the plants under them
TREE_GROUPS = (816, 916)             # groups of 30 trees, ~30-40 m across
TREE_ROWS = (527, 915)               # rows of ~80 trees, ~35 x 11 m (a hedgerow's trees)
TOWN_CLUSTERS = ((2, 27, 11, 3), (1, 4), (12, 7), (28, 29))
FOREST_ROADS = (146, 145)
OFF_MIDDLE = (37, 87, 158, 176, 207)   # road tiles whose crossings miss the edge middles: not used
TOWN_MIN_BUILDINGS = 300   # D-Day's town hexes hold 338-751 building parts; a farm with a road holds 13-67
SINGLE_TOWNS = (17, 7, 25, 9, 1)   # town tiles a road runs through: a town of one hex where no cluster fits

# D-Day's own map: its pictures lie there (the grown map's cells beyond hold copies of its middle cell)
DDAY_W = 12 * C.CASE
DDAY_H = 8 * C.CASE
EDGE_PAD = 1.0 * C.M               # a picture's hex this far inside D-Day's edge at least (a pixel and some)
WET_MAX = 0.02                     # a picture with more of D-Day's water than this shows a river bed
WET_STEP = 2.0 * C.M               # the wet share is measured on points this far apart
# the stickers D-Day draws its roads with (the town streets' paving too); Trottoir* is the pavement beside a street,
# Chemin_Terre* a farm track: not road
ASPHALT = ("Route_Bitume", "Route_Bitu_Demi", "Bitume_Base", "Route_asphalte_Degrade", "Route_Paves",
           "Route_PavesSansAlpha", "Route_PavesSansAlpha_Triangle", "Asphalte_ruelle", "asphalte_ruelle_01")
VERGE = "Route_Bitume_Bords"       # a road's verge, the road on its right-hand side (and a river's bank, see below)
VERGE_PAIR_M = 16.0                # a verge's partner across the road at most this far: a road's verges lie 10.6-11.6 m
#                                    apart (13-16 m in a junction's mouth); D-Day lines its rivers' banks with the same
#                                    sticker 20-50 m apart (tiles 37, 87-89, 100, 121-125, 155-158, 176, 207: no road)
LINK_M = 22.0                      # a road's stickers lie about 6 m apart along it
TALL_ROAD_M = 4.0                  # nothing standing up this near a road line (else the trucks drive through it)
ROAD_OFF_M = 8.0                   # a road line at most this far from D-Day's own road (its road pieces' centre line):
#                                    the asphalt is ~10.6 m wide and a junction's corner rounds off up to ~7.5 m from
#                                    both centre lines; farther, the line runs off the asphalt


def site(i: int, j: int) -> tuple[float, float]:
    return ORIGIN[0] + i * BI[0] + j * BJ[0], ORIGIN[1] + i * BI[1] + j * BJ[1]


def site_of(x: float, y: float) -> tuple[int, int]:
    """The lattice site whose hex holds (x, y)."""
    # solve (x, y) - ORIGIN = i BI + j BJ, then the nearest of the 4 surrounding sites
    dx, dy = x - ORIGIN[0], y - ORIGIN[1]
    j = dx / BJ[0]
    i = (dy - j * BJ[1]) / BI[1]
    best = None
    for ii in (math.floor(i), math.ceil(i)):
        for jj in (math.floor(j), math.ceil(j)):
            for di, dj in ((0, 0), (1, -1), (-1, 1)):
                sx, sy = site(ii + di, jj + dj)
                d = (sx - x) ** 2 + (sy - y) ** 2
                if best is None or d < best[0]:
                    best = (d, ii + di, jj + dj)
    return best[1], best[2]


def edge_mid(cx: float, cy: float, e: int, r: float = HEX_R) -> tuple[float, float]:
    a = math.radians(30 + 60 * e)
    return cx + r * math.cos(a), cy + r * math.sin(a)


def corners(cx: float, cy: float, r: float = HEX_RC) -> list[tuple[float, float]]:
    return [(cx + r * math.cos(math.radians(60 * k)), cy + r * math.sin(math.radians(60 * k))) for k in range(6)]


def rotate(x: float, y: float, deg: float) -> tuple[float, float]:
    a = math.radians(deg)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


def inside_dday(x: float, y: float) -> bool:
    """Whether the lattice hex about (x, y) lies wholly on D-Day's own 12 x 8 cells (its corners face 0 + 60 k
    degrees: it reaches HEX_RC east and west, HEX_R north and south)."""
    return (HEX_RC + EDGE_PAD <= x <= DDAY_W - HEX_RC - EDGE_PAD
            and HEX_R + EDGE_PAD <= y <= DDAY_H - HEX_R - EDGE_PAD)


@dataclass
class Tile:
    id: int
    edges: tuple = ()          # local edges a road leaves by
    roads: list = field(default_factory=list)   # local road polylines (map units), each [[x, y], ...]
    trees: int = 0
    objects: int = 0
    multi: bool = False
    best: tuple | None = None   # (x, y, turn): D-Day's place whose ground picture this tile is drawn with best;
    #                             None where that picture isn't wholly on D-Day's map
    rgb: tuple | None = None
    buildings: int = 0
    wet: float = 0.0            # the share of the picture's hex (at best) under D-Day's water
    on_lattice: bool = True     # D-Day lays it turned in 60 degree steps (its own edges facing 30 + 60 e)
    road_src: str = ""          # "stickers": its road lines follow its asphalt; "fallback": straight lines; "": none
    road_tall: tuple = ()       # per road line: how many things standing up within TALL_ROAD_M of it
    road_off: tuple = ()        # per road line: the farthest it strays from D-Day's own road in the tile (metres;
    #                             None: D-Day lays no road in this tile)
    bad_lines: tuple = ()       # the road lines (by index) that are straight, stray off D-Day's road or pass
    #                             something standing up
    bad_road: bool = False      # any bad line: not a road tile (a town tile keeps its lines)

    @property
    def is_town(self) -> bool:
        return self.buildings >= TOWN_MIN_BUILDINGS

    @property
    def usable(self) -> bool:
        """Whether the tile may be laid at all: its picture is on D-Day's map and D-Day lays it on the lattice."""
        return self.best is not None and self.on_lattice

    @property
    def dry(self) -> bool:
        return self.wet <= WET_MAX

    def world_edges(self, turn: int) -> frozenset:
        return frozenset((e + turn // 60) % 6 for e in self.edges)


def _verge_centres(verges) -> np.ndarray:
    """The road's centre beside its verge stickers `verges` ((x, y, turn radians) each): every verge paired with
    the nearest verge across the road (facing the other way, each on the other's road side, more across than along
    it, within VERGE_PAIR_M), and the middle between the two. D-Day draws parts of its roads with their verges
    alone (most branches of its 4-road tiles, the town tiles' main roads), and a verge lies 5.3 m off the road's
    centre, so the verges themselves would lead a line along the road's side, through its hedges. A river's banks
    (the same sticker, 20-50 m apart) pair with nothing."""
    v = np.asarray(verges, float).reshape(-1, 3)
    if len(v) < 2:
        return np.zeros((0, 2))
    xy = v[:, :2]
    along = np.stack([np.cos(v[:, 2]), np.sin(v[:, 2])], axis=1)
    road = np.stack([np.sin(v[:, 2]), -np.cos(v[:, 2])], axis=1)   # toward the road (x east, y south)
    out = []
    for i in range(len(v)):
        rel = xy - xy[i]
        dist = np.hypot(rel[:, 0], rel[:, 1])
        across = rel @ road[i]
        ok = ((dist > 0) & (dist <= VERGE_PAIR_M * C.M) & (across > np.abs(rel @ along[i]))
              & (-(rel * road).sum(axis=1) > 0) & (along @ along[i] < -0.5))
        if ok.any():
            j = np.flatnonzero(ok)[np.argmin(dist[ok])]
            out.append((xy[i] + xy[j]) / 2.0)
    return np.asarray(out, float).reshape(-1, 2)


def _road_paths(pts: np.ndarray, edges: tuple) -> tuple[list, bool]:
    """Local road polylines through the road's centre points `pts` (n, 2: map units), from each road edge's middle,
    and whether they follow those points (False: the points reach no edge, so straight lines to the hex's middle).
    One edge (a dead end): a line from its middle to the road's far end. Two: one line between them. More: the line
    between the two edges farthest apart along the road, then a line from each other edge's middle to the nearest
    point of the lines before it, so no piece of road is drawn twice and no line cuts a junction's corner through
    the field (roadnet joins a line's end to the nearest point of the road already there).
    A step between two points costs its length squared: a line keeps to the chain of points, stepping a few metres
    at a time, and jumps a gap (up to LINK_M) only where the stickers leave one."""
    mids = [edge_mid(0.0, 0.0, e) for e in edges]
    nodes = [tuple(p) for p in pts] + mids
    n = len(nodes)
    xy = np.asarray(nodes)
    link = LINK_M * C.M
    adj = [[] for _ in range(n)]
    for a in range(n):
        d = np.hypot(*(xy - xy[a]).T)
        for b in np.nonzero((d > 0) & (d <= link))[0]:
            adj[a].append((int(b), float(d[b])))

    def dijkstra(srcs):
        """(cost, length along the way, previous point) from the nearest of `srcs`, for every point."""
        dist, length, prev = [math.inf] * n, [0.0] * n, [-1] * n
        q = []
        for s in srcs:
            dist[s] = 0.0
            q.append((0.0, s))
        heapq.heapify(q)
        while q:
            d, u = heapq.heappop(q)
            if d > dist[u]:
                continue
            for v, w in adj[u]:
                if d + w * w < dist[v]:
                    dist[v], length[v], prev[v] = d + w * w, length[u] + w, u
                    heapq.heappush(q, (d + w * w, v))
        return dist, length, prev

    def path(prev, dst):              # the points from dst back to the run's source
        out = []
        while dst != -1:
            out.append(dst)
            dst = prev[dst]
        return out

    def line(ix):
        return [list(nodes[v]) for v in ix]
    starts = [len(pts) + k for k in range(len(edges))]
    runs = [dijkstra([s]) for s in starts]
    if len(edges) == 1:              # a dead end: from its edge to the asphalt's far end
        dist, length, prev = runs[0]
        ends = [v for v in range(len(pts)) if math.isfinite(dist[v])]
        if ends:
            return [line(path(prev, max(ends, key=lambda v: length[v]))[::-1])], True
        return [[list(mids[0]), [0.0, 0.0]]], False
    if not all(math.isfinite(runs[0][0][s]) for s in starts):
        if len(edges) == 2:
            return [[list(mids[0]), [0.0, 0.0], list(mids[1])]], False
        return [[list(m), [0.0, 0.0]] for m in mids], False
    a, b = max(((a, b) for a in range(len(edges)) for b in range(a + 1, len(edges))),
               key=lambda ab: runs[ab[0]][1][starts[ab[1]]])
    first = path(runs[a][2], starts[b])[::-1]     # from edge a's middle to edge b's
    out, drawn = [line(first)], set(first)
    for k in range(len(edges)):
        if k not in (a, b):
            ix = path(dijkstra(sorted(drawn))[2], starts[k])   # from edge k's middle to the road drawn
            out.append(line(ix))
            drawn |= set(ix)
    return out, True


def _near(p: np.ndarray, line, r: float) -> int:
    """How many of the points `p` (n, 2) lie within `r` of the polyline `line` (map units)."""
    if not len(p):
        return 0
    ln = np.asarray(line, float)
    best = np.full(len(p), np.inf)
    for a, b in zip(ln[:-1], ln[1:]):
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
        best = np.minimum(best, np.hypot(*(p - (a + t[:, None] * ab)).T))
    return int((best <= r).sum())


def _block_road(sc, tid: int) -> np.ndarray:
    """D-Day's own road in tile `tid` (the road pieces its block holds, what D-Day's units and trucks drive along):
    points about a metre apart along its centre line, about the tile's middle (map units; none where the tile holds
    no road)."""
    import struct
    from rusemod.scenery import IDENTITY, compose
    out = []
    todo = [(tid, IDENTITY)]
    while todo:
        i, m = todo.pop()
        for it in sc.blocks[i].items:
            if it.kind == "child":
                todo.append((sc._by_offset[it.child_offset], compose(m, it.matrix())))
            elif it.kind == "road":           # a cubic Bezier, as rusemod.scenery.Scenery.roads reads it
                f = struct.unpack_from("<12f", it.data)
                local = ((f[0], f[1]), (f[0] + f[3], f[1] + f[4]), (f[6] + f[9], f[7] + f[10]), (f[6], f[7]))
                ctrl = np.asarray([(m[0] * x + m[1] * y + m[3], m[4] * x + m[5] * y + m[7]) for x, y in local])
                n = max(2, math.ceil(np.hypot(*np.diff(ctrl, axis=0).T).sum() / C.M) + 1)
                s = np.linspace(0.0, 1.0, n)[:, None]
                out.append((1 - s) ** 3 * ctrl[0] + 3 * (1 - s) ** 2 * s * ctrl[1] + 3 * (1 - s) * s * s * ctrl[2]
                           + s ** 3 * ctrl[3])
    return np.concatenate(out) if out else np.zeros((0, 2))


def _stray(line, ref: np.ndarray) -> float | None:
    """The farthest the polyline `line` gets from the points `ref` (metres; None without any)."""
    if not len(ref):
        return None
    ln = np.asarray(line, float)
    pts = [ln[:1]]
    for a, b in zip(ln[:-1], ln[1:]):
        k = max(1, math.ceil(math.hypot(*(b - a)) / C.M))
        pts.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    far = 0.0
    for p in np.concatenate(pts):
        far = max(far, float(np.hypot(*(ref - p).T).min()))
    return round(far / C.M, 1)


def _hex_points(step: float) -> tuple[np.ndarray, np.ndarray]:
    """A square grid `step` apart over a lattice hex about (0, 0): (its coordinates along x and y, the mask of the
    points inside the hex, [y, x])."""
    g = np.arange(-HEX_RC, HEX_RC + step / 2, step)
    gx, gy = np.meshgrid(g, g)
    inside = np.ones(gx.shape, bool)
    for e in range(6):
        a = math.radians(30 + 60 * e)
        inside &= gx * math.cos(a) + gy * math.sin(a) <= HEX_R
    return g, inside


def _wet_shares(places: dict, log=print) -> dict:
    """{tile: the share of its picture's hex under D-Day's water} for `places` ({tile: (x, y, ...)}): D-Day's
    highdef.tms water triangles, the water above the ground (depth > 0) at points WET_STEP apart."""
    from rusemod.build import find_pack
    from rusemod.edat import Edat
    from rusemod.tms import Tms
    from rusemod.water import CASE as WCASE, _water_triangles
    from . import dday
    with Edat.open(str(find_pack(C.GAME, f"DataMap{dday.PACK}_v09.dat"))) as arc:
        tms = Tms(bytes(arc.read(arc.find("output\\highdef.tms"))))
    seen = {}
    cases = (round(DDAY_W / WCASE), round(DDAY_H / WCASE))
    for tris in _water_triangles(tms, cases).values():   # (a triangle is listed in every water cell it touches)
        for xy, dep, _lvl in tris:
            seen[tuple(map(tuple, xy))] = dep
    tri = np.asarray([[c for p in k for c in p] for k in seen], float).reshape(-1, 6)
    dep = np.asarray(list(seen.values()), float).reshape(-1, 3)
    lo_x, hi_x = tri[:, 0::2].min(axis=1), tri[:, 0::2].max(axis=1)
    lo_y, hi_y = tri[:, 1::2].min(axis=1), tri[:, 1::2].max(axis=1)
    g, inside = _hex_points(WET_STEP)
    n = len(g)
    out = {}
    for tid, (bx, by, *_r) in places.items():
        x0, y0 = bx + g[0], by + g[0]
        wet = np.zeros((n, n), bool)
        sel = np.flatnonzero((hi_x >= bx - HEX_RC) & (lo_x <= bx + HEX_RC)
                             & (hi_y >= by - HEX_RC) & (lo_y <= by + HEX_RC))
        for k in sel:
            i0, i1 = max(math.ceil((lo_x[k] - x0) / WET_STEP), 0), min(math.floor((hi_x[k] - x0) / WET_STEP), n - 1)
            j0, j1 = max(math.ceil((lo_y[k] - y0) / WET_STEP), 0), min(math.floor((hi_y[k] - y0) / WET_STEP), n - 1)
            if i0 > i1 or j0 > j1:
                continue
            px, py = np.meshgrid(x0 + np.arange(i0, i1 + 1) * WET_STEP, y0 + np.arange(j0, j1 + 1) * WET_STEP)
            ax, ay, bx2, by2, cx, cy = tri[k]
            den = (by2 - cy) * (ax - cx) + (cx - bx2) * (ay - cy)
            if den == 0:
                continue
            l1 = ((by2 - cy) * (px - cx) + (cx - bx2) * (py - cy)) / den
            l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
            l3 = 1.0 - l1 - l2
            under = (l1 >= 0) & (l2 >= 0) & (l3 >= 0) & (l1 * dep[k, 0] + l2 * dep[k, 1] + l3 * dep[k, 2] > 0)
            wet[j0:j1 + 1, i0:i1 + 1] |= under
        out[tid] = float(wet[inside].mean())
    log(f"D-Day tiles: water measured under {len(out)} pictures ({len(tri):,} water triangles)")
    return out


def _from_json(tid: int, v: dict) -> Tile:
    return Tile(tid, tuple(v["edges"]), v["roads"], v["trees"], v["objects"], v["multi"],
                tuple(v["best"]) if v["best"] else None, tuple(v["rgb"]) if v["rgb"] else None, v.get("buildings", 0),
                v["wet"], v["on_lattice"], v["road_src"], tuple(v["road_tall"]), tuple(v["road_off"]),
                tuple(v["bad_lines"]), v["bad_road"])


def load(log=print) -> dict[int, Tile]:
    if CACHE.exists():
        raw = json.loads(CACHE.read_text(encoding="utf-8"))
        if raw.get("version") == CACHE_VERSION:
            return {int(k): _from_json(int(k), v) for k, v in raw["tiles"].items()}
    from rusemod.scenery import IDENTITY
    from . import dday
    from .hexdress import _tall
    sc, descs = dday._read_game()
    table = json.loads((DATA / "tile_table.json").read_text(encoding="utf-8"))
    classes = json.loads((DATA / "tile_classes.json").read_text(encoding="utf-8"))

    def stands_up(nm: str) -> bool:      # (the trees by their category too: Charme, Chataigner, Epicea...)
        d = descs.get(nm)
        return d is not None and not d.bridge and (_tall(nm, d.group)
                                                   or (d.category or "").startswith("Vegetation/Arbres"))
    tiles = {}
    for k, v in table.items():
        tid = int(k)
        c = classes.get(k, {})
        t = Tile(tid, tuple(sorted(e[0] for e in v.get("edges", []))), [], v.get("trees", 0), v.get("objects", 0),
                 bool(v.get("multi")), tuple(c["best_place"]) if c.get("best_place") else None,
                 tuple(c["rgb"]) if c.get("rgb") else None, v.get("buildings", 0))
        if t.best is not None:
            t.on_lattice = round(t.best[2]) % 60 == 0
        if t.edges and not t.multi and tid not in OFF_MIDDLE:
            asphalt, verges, tall = [], [], []
            for s, m in sc.walk(tid, IDENTITY):
                nm = sc.names[s]
                short = nm.rsplit("/", 1)[-1]
                if short in ASPHALT:
                    asphalt.append((m[3], m[7]))
                elif short == VERGE:
                    verges.append((m[3], m[7], math.atan2(m[4], m[0])))
                elif stands_up(nm):
                    tall.append((m[3], m[7]))
            pts = np.concatenate([np.asarray(asphalt, float).reshape(-1, 2), _verge_centres(verges)])
            ref = _block_road(sc, tid)
            if len(ref) and len(pts):     # the asphalt D-Day's own road runs on (not a town's lanes and yards)
                on = np.asarray([np.hypot(*(ref - p).T).min() for p in pts]) <= ROAD_OFF_M * C.M
                pts = pts[on]
            t.roads, follows = _road_paths(pts, t.edges)
            t.road_src = "stickers" if follows else "fallback"
            tall = np.asarray(tall, float).reshape(-1, 2)
            t.road_tall = tuple(_near(tall, ln, TALL_ROAD_M * C.M) for ln in t.roads)
            t.road_off = tuple(_stray(ln, ref) for ln in t.roads)
            t.bad_lines = tuple(i for i, (nb, off) in enumerate(zip(t.road_tall, t.road_off))
                                if nb or not follows or off is None or off > ROAD_OFF_M)
            t.bad_road = bool(t.bad_lines)
        tiles[tid] = t
    for tid, w in _wet_shares({tid: t.best for tid, t in tiles.items() if t.best is not None}, log).items():
        tiles[tid].wet = round(w, 4)
    off = [t.id for t in tiles.values() if t.best is not None and not inside_dday(t.best[0], t.best[1])]
    for tid in off:
        tiles[tid].best = None
    C.BUILD.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"version": CACHE_VERSION,
                                 "tiles": {str(t.id): {"edges": list(t.edges), "roads": t.roads, "trees": t.trees,
                                                       "objects": t.objects, "multi": t.multi,
                                                       "best": list(t.best) if t.best else None,
                                                       "rgb": list(t.rgb) if t.rgb else None,
                                                       "buildings": t.buildings, "wet": t.wet,
                                                       "on_lattice": t.on_lattice, "road_src": t.road_src,
                                                       "road_tall": list(t.road_tall),
                                                       "road_off": list(t.road_off),
                                                       "bad_lines": list(t.bad_lines), "bad_road": t.bad_road}
                                           for t in tiles.values()}}), encoding="utf-8")
    roads = [t for t in tiles.values() if t.roads]
    log(f"D-Day tiles: {len(tiles)} read, {len(roads)} with roads "
        f"({sum(1 for t in roads if t.road_src == 'fallback')} with no asphalt to an edge, "
        f"bad road lines on {', '.join(str(t.id) for t in roads if t.bad_road) or 'none'}); "
        f"pictures off D-Day's map: {', '.join(map(str, off)) or 'none'}; "
        f"off the lattice: {', '.join(str(t.id) for t in tiles.values() if not t.on_lattice) or 'none'}; "
        f"wet: {', '.join(str(t.id) for t in tiles.values() if not t.dry) or 'none'}")
    return tiles


def placements(block_ids) -> dict[int, list]:
    """D-Day's own places of these blocks (from its top block): {block: [(x, y, turn degrees), ...]}."""
    from . import dday
    sc, _d = dday._read_game()
    want = set(block_ids)
    out: dict[int, list] = {}
    for it in sc.blocks[0].items:
        if it.kind != "child":
            continue
        b = sc._by_offset.get(it.child_offset)
        if b in want:
            m = it.matrix()
            out.setdefault(b, []).append((m[3], m[7], math.degrees(math.atan2(m[4], m[0]))))
    return out


def dry_pool(tiles: dict[int, Tile], ids) -> tuple:
    """The tiles of `ids` (a class's tiles: FARM, FOREST, MARSH) that may be laid anywhere: usable and dry."""
    return tuple(i for i in ids if i in tiles and tiles[i].usable and tiles[i].dry)


def _road_candidates(tiles: dict[int, Tile]) -> list[Tile]:
    """The single-hex road tiles a country road may be laid with: on the lattice, their picture on D-Day's map,
    their road line along their asphalt and clear of anything standing up (a town's tile isn't a country road)."""
    return [t for t in tiles.values() if t.edges and not t.multi and t.id not in OFF_MIDDLE and t.roads
            and t.usable and not t.bad_road and not t.is_town]


def road_tiles(tiles: dict[int, Tile], forest: bool = False) -> dict[frozenset, list[tuple[int, int]]]:
    """{world edge set: [(tile, turn), ...]} for every single-hex road tile turned every 60 degrees (_road_candidates).
    A wet tile (its picture holds a D-Day river) only for a set no dry tile offers: the forest's sets fall back on
    the country's (hexplan), so a forest road's wet tile gives way to a dry tile of either."""
    cands = _road_candidates(tiles)
    dry_sets = {t.world_edges(turn) for t in cands if t.dry and (forest or t.id not in FOREST_ROADS)
                for turn in range(0, 360, 60)}
    out: dict[frozenset, list] = {}
    for t in cands:
        if (t.id in FOREST_ROADS) != forest:
            continue
        for turn in range(0, 360, 60):
            w = t.world_edges(turn)
            if t.dry or w not in dry_sets:
                out.setdefault(w, []).append((t.id, turn))
    return out


def wet_only_sets(tiles: dict[int, Tile]) -> set[frozenset]:
    """The world edge sets road_tiles offers only wet tiles for: a road there stamps a D-Day river bed onto its
    hex, so hexplan's roads avoid these where they can."""
    return {w for w, opts in road_tiles(tiles).items() if not any(tiles[tid].dry for tid, _turn in opts)}
