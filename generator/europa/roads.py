"""The road network: every town, HQ and depot joined in one network per landmass (design decision, 2026-11-07:
"connect everything with roads"), the real highways followed where Natural Earth has them.

1. A cost raster of the frame: land 1 per pixel, more on slopes, in woods and where a river must be bridged, much
   less along Natural Earth's major and secondary highways (so paths follow them), impassable at sea and on lakes
   except over the causeways.
2. Candidate links: a Delaunay triangulation of the nodes, links up to MAX_LINK_KM long.
3. A greedy spanner over them, shortest first: a link is built (its least-cost path, skimage MCP) unless the network
   already joins its ends within STRETCH times its own cost. Every built path makes its pixels cheap for the next
   ones, so roads merge into trunks instead of running side by side.
4. The paths become polylines in map units, simplified and smoothed.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay

from . import config as C
from . import geo

MAX_LINK_KM = 420.0       # longest candidate link (real km)
STRETCH = 1.6             # a link is skipped when the network already joins its ends within this times its cost
HIGHWAY = 0.45            # cost of a pixel on a Natural Earth major highway
SECONDARY = 0.6
BUILT = 0.5              # cost of a pixel on a road already built here
SLOPE_K = 0.06            # extra cost per metre-per-km of slope (real)
RIVER = 12.0              # extra cost of a pixel of river to bridge
FOREST = 0.25


@dataclass
class Node:
    key: str              # "town:<name>", "hq:<n>", "depot:<n>"
    x: float              # map units
    y: float


@dataclass
class Network:
    nodes: list[Node]
    links: list[tuple[int, int, float]] = field(default_factory=list)   # (a, b, real km along the road)
    paths: list[np.ndarray] = field(default_factory=list)               # pixel paths (rows, cols) per link
    lines: list[np.ndarray] = field(default_factory=list)               # map-unit polylines per link
    unreached: list[str] = field(default_factory=list)
    on: np.ndarray | None = None                                        # the network's pixels


def cost_raster(grid: geo.Grid, walk: np.ndarray, elev: np.ndarray, rivers: np.ndarray, forest: np.ndarray,
                highways: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Cost of crossing each pixel (inf where no road can go). All inputs are grid-shaped; `walk` True on land a
    road may cross (land, causeways), `rivers` True on river pixels to bridge."""
    km_px = (C.X1 - C.X0) / grid.cols
    gy, gx = np.gradient(elev.astype(np.float64), km_px)
    slope = np.hypot(gx, gy)                       # real metres per real km
    cost = 1.0 + SLOPE_K * slope + FOREST * forest
    cost = np.where(secondary, np.minimum(cost, SECONDARY + 0.3 * SLOPE_K * slope), cost)
    cost = np.where(highways, np.minimum(cost, HIGHWAY + 0.3 * SLOPE_K * slope), cost)
    cost = cost + RIVER * rivers
    cost[~walk] = np.inf
    return cost


def _px(grid: geo.Grid, n: Node) -> tuple[int, int]:
    cw, ch = grid.cell
    return min(grid.rows - 1, int(n.y / ch)), min(grid.cols - 1, int(n.x / cw))


def _snap(cost: np.ndarray, rc: tuple[int, int]) -> tuple[int, int]:
    """The nearest passable pixel."""
    if np.isfinite(cost[rc]):
        return rc
    r, c = rc
    for rad in range(1, 40):
        r0, r1 = max(0, r - rad), min(cost.shape[0], r + rad + 1)
        c0, c1 = max(0, c - rad), min(cost.shape[1], c + rad + 1)
        win = np.isfinite(cost[r0:r1, c0:c1])
        if win.any():
            pts = np.argwhere(win)
            d = (pts[:, 0] + r0 - r) ** 2 + (pts[:, 1] + c0 - c) ** 2
            p = pts[int(np.argmin(d))]
            return int(p[0] + r0), int(p[1] + c0)
    return rc


def _net_dist(adj: dict, a: int, b: int, limit: float) -> float:
    """Dijkstra over built links, stopping past `limit`."""
    best = {a: 0.0}
    q = [(0.0, a)]
    while q:
        d, u = heapq.heappop(q)
        if u == b:
            return d
        if d > limit or d > best.get(u, np.inf):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < best.get(v, np.inf):
                best[v] = nd
                heapq.heappush(q, (nd, v))
    return np.inf


def _path(cost: np.ndarray, ra, rb, pad: int = 60):
    from skimage.graph import MCP_Geometric
    r0 = max(0, min(ra[0], rb[0]) - pad)
    r1 = min(cost.shape[0], max(ra[0], rb[0]) + pad + 1)
    c0 = max(0, min(ra[1], rb[1]) - pad)
    c1 = min(cost.shape[1], max(ra[1], rb[1]) + pad + 1)
    sub = cost[r0:r1, c0:c1]
    m = MCP_Geometric(np.where(np.isfinite(sub), sub, -1.0), fully_connected=True)
    start, end = (ra[0] - r0, ra[1] - c0), (rb[0] - r0, rb[1] - c0)
    costs, _tb = m.find_costs([start], [end])
    if start == end or not np.isfinite(costs[end]):
        return None
    return np.array(m.traceback(end)) + [r0, c0]


def build(grid: geo.Grid, cost: np.ndarray, nodes: list[Node], budget_km: float, log=print) -> Network:
    """Phase A: every node joined (Kruskal over the candidate links, shortest first, each built as its least-cost
    path, making its pixels cheap for the next). Phase B: shortcuts by the spanner's test (STRETCH) while the network
    (its pixels counted once) stays under `budget_km` (real km)."""
    net = Network(nodes)
    cost = cost.copy()
    px = [_snap(cost, _px(grid, n)) for n in nodes]
    km_px = (C.X1 - C.X0) / grid.cols
    pts = np.array([[n.x, n.y] for n in nodes])
    tri = Delaunay(pts)
    cand = set()
    for s_ in tri.simplices:
        for i in range(3):
            a, b = sorted((int(s_[i]), int(s_[(i + 1) % 3])))
            cand.add((a, b))
    per_km = C.MAP_W / (C.X1 - C.X0)
    cand = sorted(c for c in ((np.hypot(*(pts[a] - pts[b])) / per_km, a, b) for a, b in cand) if c[0] <= MAX_LINK_KM)
    on = np.zeros(cost.shape, bool)       # the network's pixels
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    adj: dict[int, list] = {}

    def lay(a, b, path):
        length = float(np.hypot(*np.diff(path, axis=0).T).sum()) * km_px
        net.links.append((a, b, length))
        net.paths.append(path)
        adj.setdefault(a, []).append((b, length))
        adj.setdefault(b, []).append((a, length))
        cost[path[:, 0], path[:, 1]] = np.minimum(cost[path[:, 0], path[:, 1]], BUILT)
        on[path[:, 0], path[:, 1]] = True
        parent[find(a)] = find(b)
    # phase A: join everything
    for km, a, b in cand:
        if find(a) == find(b):
            continue
        path = _path(cost, px[a], px[b])
        if path is None:
            continue
        lay(a, b, path)
    tree_km = on.sum() * km_px
    # phase B: shortcuts while the budget lasts
    extra = 0
    for km, a, b in cand:
        if on.sum() * km_px >= budget_km:
            break
        if _net_dist(adj, a, b, STRETCH * km * 1.25) <= STRETCH * km * 1.25:
            continue
        path = _path(cost, px[a], px[b])
        if path is None:
            continue
        length = float(np.hypot(*np.diff(path, axis=0).T).sum()) * km_px
        if length > 2.2 * km + 3 * km_px or _net_dist(adj, a, b, STRETCH * length) <= STRETCH * length:
            continue
        new_px = (~on[path[:, 0], path[:, 1]]).sum() * km_px
        if on.sum() * km_px + new_px > budget_km:
            continue
        lay(a, b, path)
        extra += 1
    net.on = on
    linked = {a for a, _b, _c in net.links} | {b for _a, b, _c in net.links}
    net.unreached = [nodes[i].key for i in range(len(nodes)) if i not in linked]
    log(f"roads: {len(cand)} candidate links; joining {tree_km:,.0f} km, {extra} shortcuts, network "
        f"{on.sum() * km_px:,.0f} km real (budget {budget_km:,.0f}); {len(net.unreached)} nodes unlinked")
    return net


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def graph_lines(grid: geo.Grid, on: np.ndarray, nodes: list[Node], tol_px: float = 0.7) -> list[np.ndarray]:
    """The network's pixels as polylines (map units) between its junctions and ends, each stretch in one line only:
    one [[road]] each, joined at their ends (roads.toml `join`)."""
    from skimage.morphology import skeletonize
    sk = skeletonize(on)
    rows, cols = sk.shape
    pad = np.pad(sk, 1)
    deg = np.zeros(sk.shape, np.int32)
    for dy, dx in _NB:
        deg += pad[1 + dy:1 + dy + rows, 1 + dx:1 + dx + cols]
    deg = deg * sk
    node = sk & (deg != 2)
    cw, ch = grid.cell

    def nbrs(r, c):
        for dy, dx in _NB:
            rr, cc = r + dy, c + dx
            if 0 <= rr < rows and 0 <= cc < cols and sk[rr, cc]:
                yield rr, cc
    used = set()          # pixel steps walked (both ways)
    raw = []
    for r, c in zip(*np.nonzero(node)):
        for q in nbrs(r, c):
            if ((r, c), q) in used:
                continue
            chain = [(r, c), q]
            used.add(((r, c), q))
            used.add((q, (r, c)))
            prev, cur = (r, c), q
            while not node[cur]:
                nxt = [w for w in nbrs(*cur) if w != prev and (cur, w) not in used]
                if not nxt:
                    break
                # prefer the straight (4-neighbour) step, as the skeleton's corners hold both
                nxt.sort(key=lambda w: abs(w[0] - cur[0]) + abs(w[1] - cur[1]))
                w = nxt[0]
                used.add((cur, w))
                used.add((w, cur))
                prev, cur = cur, w
                chain.append(cur)
            raw.append(chain)
    nxy = np.array([[n.x, n.y] for n in nodes])
    out = []
    for chain in raw:
        if len(chain) < 2:
            continue
        arr = np.array(chain, dtype=float)
        xy = np.stack([(arr[:, 1] + 0.5) * cw, (arr[:, 0] + 0.5) * ch], axis=1)
        for k in (0, -1):        # an end on a town's pixel goes to the town's own place
            d = np.hypot(nxy[:, 0] - xy[k, 0], nxy[:, 1] - xy[k, 1])
            i = int(np.argmin(d))
            if d[i] < 1.6 * cw:
                xy[k] = nxy[i]
        xy = geo.simplify(xy, tol_px * cw)
        if len(xy) >= 2 and np.hypot(*(xy[-1] - xy[0])) + np.hypot(*np.diff(xy, axis=0).T).sum() > 0:
            out.append(chaikin(xy) if len(xy) > 2 else xy)
    return out


def components(net: Network) -> list[set[int]]:
    parent = list(range(len(net.nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, _c in net.links:
        parent[find(a)] = find(b)
    groups: dict[int, set] = {}
    for i in range(len(net.nodes)):
        groups.setdefault(find(i), set()).add(i)
    return sorted(groups.values(), key=len, reverse=True)


def chaikin(line: np.ndarray, rounds: int = 2) -> np.ndarray:
    for _ in range(rounds):
        if len(line) < 3:
            return line
        q = 0.75 * line[:-1] + 0.25 * line[1:]
        r = 0.25 * line[:-1] + 0.75 * line[1:]
        mid = np.empty((2 * (len(line) - 1), 2))
        mid[0::2], mid[1::2] = q, r
        line = np.vstack([line[:1], mid, line[-1:]])
    return line


def to_lines(grid: geo.Grid, net: Network, tol_px: float = 0.8) -> None:
    """Each link's pixel path as a map-unit polyline from its first node to its last (simplified, smoothed)."""
    cw, ch = grid.cell
    net.lines = []
    for (a, b, _c), path in zip(net.links, net.paths):
        xy = np.stack([(path[:, 1] + 0.5) * cw, (path[:, 0] + 0.5) * ch], axis=1)
        xy[0] = (net.nodes[a].x, net.nodes[a].y)
        xy[-1] = (net.nodes[b].x, net.nodes[b].y)
        xy = geo.simplify(xy, tol_px * cw)
        net.lines.append(chaikin(xy))
