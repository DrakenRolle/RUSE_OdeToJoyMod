"""The map's towns: Natural Earth's populated places, thinned to an even spread (design decision,
2026-11-07: "spread the towns evenly").

Greedy Poisson-disc selection by importance: capitals first, then by population; a place is taken only when no taken
place lies within the spacing (in map units), which shrinks a little for big cities, so the towns cover Europe evenly
instead of crowding the Ruhr or the Po valley while Spain's interior stays empty. Land only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C
from . import geo
from . import project as P

SPACING_M = 1150.0          # game metres between towns (~114 km real at 1:99)
CAPITAL_SPACING_M = 600.0   # capitals may sit closer to a town already taken
MIN_POP = 20000


@dataclass
class Town:
    name: str
    name_en: str
    country: str        # ADM0_A3
    pop: int
    capital: bool
    x: float            # map units
    y: float
    lon: float
    lat: float

    @property
    def rank(self) -> int:
        """0 metropolis (>= 2 M), 1 big city (>= 500 k), 2 city (>= 100 k), 3 town."""
        return 0 if self.pop >= 2_000_000 else 1 if self.pop >= 500_000 else 2 if self.pop >= 100_000 else 3


def all_places() -> list[Town]:
    out = []
    for f in geo.load("ne_10m_populated_places"):
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        if not geo.in_bbox(lon, lat):
            continue
        x, y = P.lonlat_to_map(lon, lat)
        x, y = float(x), float(y)
        if not (0 <= x <= C.MAP_W and 0 <= y <= C.MAP_H):
            continue
        pop = int(p.get("POP_MAX") or p.get("POP_MIN") or 0)
        cap = p.get("FEATURECLA", "").startswith("Admin-0 capital") and "alt" not in p.get("FEATURECLA", "")
        out.append(Town(p.get("NAME") or p.get("NAMEASCII"), p.get("NAME_EN") or p.get("NAME"), p.get("ADM0_A3") or "",
                        pop, bool(cap), x, y, lon, lat))
    return out


TARGET = 60                 # v2 (design decision, 2026-11-07): about 60 towns, capitals and big cities
CAPITAL_POP_MIN = 250_000   # capitals smaller than this (Vaduz, San Marino, Monaco, Andorra la Vella...) aren't towns
CITY_POP_MIN = 300_000


def _pick(places: list, spacing_km: float) -> list:
    per_km = C.MAP_W / (C.X1 - C.X0)
    taken: list[Town] = []
    xy = np.empty((0, 2))
    for t in places:
        need = (0.5 if t.capital else 1.0) * spacing_km * per_km
        if len(xy) and np.min(np.hypot(xy[:, 0] - t.x, xy[:, 1] - t.y)) < need:
            continue
        taken.append(t)
        xy = np.vstack([xy, [t.x, t.y]])
    return taken


def even_towns(land: np.ndarray | None = None, grid: geo.Grid | None = None, spacing_m: float | None = None,
               target: int = TARGET) -> list[Town]:
    """About `target` towns spread evenly over the land: capitals first (each at least half the spacing from the
    towns taken), then the biggest cities (the whole spacing); the spacing (real km) found by halving to hit the
    target. `spacing_m` (game metres, v1's way) fixes it instead."""
    places = [t for t in all_places()
              if (t.capital and t.pop >= CAPITAL_POP_MIN) or (not t.capital and t.pop >= CITY_POP_MIN)]
    if land is not None and grid is not None:
        cw, ch = grid.cell
        places = [t for t in places if land[min(grid.rows - 1, int(t.y / ch)), min(grid.cols - 1, int(t.x / cw))]]
    places.sort(key=lambda t: (not t.capital, -t.pop))
    if spacing_m is not None:
        return _pick(places, spacing_m * C.SCALE / 1000.0)
    lo, hi = 20.0, 1500.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if len(_pick(places, mid)) > target:
            lo = mid
        else:
            hi = mid
    return _pick(places, hi)
