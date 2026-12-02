"""Where the HQs and the supply depots go.

HQs (design decision, 2026-11-07: 8 players, 4 v 4, in capitals): team 1 (West) London, Paris, Madrid, Rome; team 2
(East) Berlin, Warsaw, Vienna, Moscow. Each stands beside its capital (not in the town's blocks), on flat dry land,
near a road, turned toward the map's middle.

D-Day (M04_Cotentin) is the map the new one is built on; its 3v3 scenario seats team 1 on items 14, 20, 21 and team 2
on 7, 29, 82 (in place order); the 4th player of each team is a [[start]] of our own. Its unseated starting points
(19, 26, 35, 83) are moved onto a seated HQ so the menu's start dots merge (rusemod.menudraw).

Depots (design decision, 2026-11-07: "spread the supply depots out"): spread evenly over the land along the road
network (Poisson disc on points sampled along the roads, DEPOT_SPACING_M apart at least), plus HQ_DEPOTS near every
HQ, none on water, none in a town's blocks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C

SCENARIO = "leveldesign_3v3_v01.scenario"
TEAMS = {
    1: [("London", (14, "p1")), ("Paris", (20, "p2")), ("Madrid", (21, "p3")), ("Rome", (None, "p4"))],
    2: [("Berlin", (7, "p1")), ("Warsaw", (29, "p2")), ("Vienna", (82, "p3")), ("Moscow", (None, "p4"))],
}
UNSEATED = (19, 26, 35, 83)        # D-Day's starting points no 4v4 layout seats: moved onto seated HQs
HQ_FROM_TOWN_M = 260.0             # game metres from the capital's middle to its HQ (outside the town)
HQ_ROAD_MOST = 30000.0             # map units: a start within this of a road (the build warns past it)
DEPOT_SPACING_KM = 150.0           # real km between depots at least (v2: in real km, so the count keeps with the scale)
DEPOT_SPACING_M = DEPOT_SPACING_KM * 1000.0 / C.SCALE   # ... in game metres
HQ_DEPOTS = 2                      # depots within reach of every HQ
HQ_DEPOT_M = (300.0, 480.0)        # their distance from the HQ (game metres)
DEPOT_FROM_TOWN_M = 140.0          # a depot at least this far from a town's middle
TRUCKS = 30


@dataclass
class HQ:
    team: int
    place: int
    town: str
    item: int | None               # D-Day's starting point moved here, or None for a [[start]]
    x: float
    y: float
    rotation: float                # radians


@dataclass
class Depot:
    x: float
    y: float
    near_hq: bool = False


def _road_points(lines: list[np.ndarray], step: float) -> np.ndarray:
    pts = []
    for ln in lines:
        seg = np.diff(ln, axis=0)
        d = np.hypot(seg[:, 0], seg[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(d)])
        for s in np.arange(step / 2, cum[-1], step):
            i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
            t = (s - cum[i]) / max(d[i], 1e-9)
            pts.append(ln[i] + t * seg[i])
    return np.asarray(pts) if pts else np.empty((0, 2))


def nearest_on_lines(lines: list[np.ndarray], x: float, y: float) -> tuple[float, float, float]:
    """The point of the roads nearest (x, y), and its distance (map units)."""
    best = (x, y, np.inf)
    p = np.array([x, y])
    for ln in lines:
        a, b = ln[:-1], ln[1:]
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        q = a + t[:, None] * ab
        d = np.hypot(*(q - p).T)
        i = int(np.argmin(d))
        if d[i] < best[2]:
            best = (float(q[i, 0]), float(q[i, 1]), float(d[i]))
    return best


def place_hqs(towns: dict, ok_at, lines: list[np.ndarray]) -> list[HQ]:
    """`towns`: name_en -> Town; `ok_at(x, y)`: whether an HQ may stand there (dry, flat, not in a town block)."""
    cx, cy = C.MAP_W / 2, C.MAP_H / 2
    out = []
    for team, seats in TEAMS.items():
        for place, (name, (item, _p)) in enumerate(seats, start=1):
            t = towns[name]
            # candidates on a ring round the town, those near a road first, then toward the map's middle
            best = None
            for r_m in (HQ_FROM_TOWN_M, HQ_FROM_TOWN_M * 1.4, HQ_FROM_TOWN_M * 1.9, HQ_FROM_TOWN_M * 2.5):
                for k in range(32):
                    a = 2 * np.pi * k / 32
                    x, y = t.x + np.cos(a) * r_m * C.M, t.y + np.sin(a) * r_m * C.M
                    if not ok_at(x, y):
                        continue
                    _qx, _qy, d = nearest_on_lines(lines, x, y)
                    toward = np.hypot(cx - x, cy - y)
                    score = (d > HQ_ROAD_MOST * 0.8, d, toward * 0.02)
                    if best is None or score < best[0]:
                        best = (score, x, y)
                if best is not None and not best[0][0]:
                    break
            if best is None:
                raise ValueError(f"no room for {name}'s HQ")
            _s, x, y = best
            rot = float(np.arctan2(cy - y, cx - x))
            out.append(HQ(team, place, name, item, float(x), float(y), rot))
    return out


def place_depots(lines: list[np.ndarray], hqs: list[HQ], towns: list, ok_at) -> list[Depot]:
    deps: list[Depot] = []
    xy = []
    town_xy = np.array([[t.x, t.y] for t in towns]) if towns else np.empty((0, 2))

    def free(x, y, spacing):
        if not ok_at(x, y):
            return False
        if len(town_xy) and np.min(np.hypot(*(town_xy - [x, y]).T)) < DEPOT_FROM_TOWN_M * C.M:
            return False
        return not xy or np.min(np.hypot(*(np.asarray(xy) - [x, y]).T)) >= spacing
    # near every HQ first: on the roads round it
    pts = _road_points(lines, 40.0 * C.M)
    for h in hqs:
        d = np.hypot(pts[:, 0] - h.x, pts[:, 1] - h.y)
        cand = pts[(d >= HQ_DEPOT_M[0] * C.M) & (d <= HQ_DEPOT_M[1] * C.M)]
        n = 0
        for x, y in cand[np.argsort(np.hypot(cand[:, 0] - h.x, cand[:, 1] - h.y))]:
            if free(x, y, 250.0 * C.M):
                deps.append(Depot(float(x), float(y), True))
                xy.append((x, y))
                n += 1
                if n == HQ_DEPOTS:
                    break
    # then evenly along the roads, a fixed order (the same every run)
    order = np.lexsort((pts[:, 0], pts[:, 1]))
    rng = np.random.default_rng(1957)          # (the Treaty of Rome's year: any fixed seed)
    order = order[rng.permutation(len(order))]
    for x, y in pts[order]:
        if free(x, y, DEPOT_SPACING_M * C.M):
            deps.append(Depot(float(x), float(y)))
            xy.append((x, y))
    return deps
