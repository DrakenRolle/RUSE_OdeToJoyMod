"""The map's ground: real elevation scaled into the game's heights, on the relief brush's heightmap.

Horizontally Europe is ~1:198 (config.SCALE). Heights true to that scale would put Mont Blanc 24 m up, invisible from
the game's camera, so they are lifted: `game_m = PEAK_M * (h / PEAK_REAL) ** GAMMA` above the sea, then shaped so
the mountains read as mountains and not as cones (playtest, 2026-11-07: the mountains looked angular and too flat;
the recipe is the relief probe's of that day, which measured the shipped maps):

  - the elevation is averaged over each sample (ELEV_SUPER x ELEV_SUPER points): one point a sample aliased the
    tiles into stripes every ~6 samples;
  - split by scale (the sea counted as 0): the relief smoothed over BASE_SIGMA samples (~10 km real) keeps its whole
    height, so a massif stands as tall as the curve says (Mont Blanc ~190 m, the Pyrenees ~145 m, Etna ~100 m), and
    only DETAIL of what is finer than that stays: the valleys, 1:40 in height against 1:198 across, had made every
    slope a cliff (p50 47 degrees);
  - the land brought down to LAND_MIN_M over its last SHORE_M before the water (a smoothstep), then smoothed by
    SMOOTH_PRE samples, its slopes held to MAX_SLOPE_DEG over all 8 neighbours (the diagonals' distance sqrt 2: over
    4 they had come out 41.5 degrees, and the 4-neighbour cap at 32 degrees bound on half the mountains, leaving
    diamond pyramids and creases along the axes), and smoothed again by SMOOTH_POST. The cap now binds on ~3 % of the
    mountains; slopes there are p50 15, p90 34, p99 45 degrees, like Italy's and Dolly's (units climb anything: nav
    has no slope rule, so a steep slope is only a look).

The coast comes from Natural Earth's land (not from the heights: the Dutch polders lie under 0 m and stay dry), with
the causeways (config.CAUSEWAYS) as land. Land stands at least LAND_MIN_M over the sea. The sea floor follows the real
bathymetry compressed into SEA_DEPTH_M (at least SHORE_DEPTH_M at the shore): shallow North Sea and Baltic, deep
Mediterranean and Atlantic, which the game's water shades by depth. The game has one water level, the sea's: a lake
is water at that level, so a lake up in the hills was a funnel down to it (39 % of the ground steeper than 35 degrees
lay within 100 m of a lake). So a lake whose shore stands more than LAKE_SHORE_M over the sea is land here (its ground
follows its shores smoothly, and the land fraction calls it land, for the rivers, the hexes and the movement); the
big low lakes (Ladoga, Vänern, Vättern, Peipus, Ilmen, the Finnish lakes, the Volga and Dnieper reservoirs, Lough
Neagh) stay water at the sea's level (fill_high_lakes).

Heights here are game metres above the map's sea (the copied map's base water level; D-Day's is 12,623 map units).
The heightmap's rows run from the SOUTH (the relief brush's top row is its high-y side: rusemod.realplace.heightmap).
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage

from . import config as C
from . import elevation
from . import geo
from . import project as P

COLS, ROWS = C.CELLS[0] * 256, C.CELLS[1] * 256   # 256 samples a cell: 4.9 game m (the close-up mesh: 9.85 m)
PEAK_REAL, PEAK_M = 4800.0, 320.0                 # the curve: 320 game m at 4,800 m real (Mont Blanc after the
GAMMA = 1.0                                       # scale split ~190 m; the shipped maps go up to 490-554 m)
BASE_SIGMA = 10.0                # samples (49 game m, ~10 km real): the scale whose relief keeps its whole height ...
DETAIL = 0.3                     # ... and the share of the finer relief that stays
SHORE_M = 20.0                   # the land comes down to LAND_MIN_M over its last this much before the water
SMOOTH_PRE = 1.5                 # samples: smoothed this much before the slope cap ...
MAX_SLOPE_DEG = 45.0             # ... the slope to each of the 8 neighbours held to this ...
SMOOTH_POST = 0.7                # ... and smoothed this much after it
LAND_MIN_M = 1.2                 # land at least this far over the sea (the shipped Blank Terrain: 10 m; a coast low)
SEA_DEPTH_M = 26.0               # the deepest sea (D-Day's ground can't go under z 0: its sea is 48.5 m up)
SHORE_DEPTH_M = 3.0              # the sea at least this deep right at the shore (a clean coastline)
LAKE_SHORE_M = 7.0               # water off the seas whose shore (its lower quarter within SHORE_M) stands higher than
                                 # this is land: Vättern's shore is 6.4 m, Balaton's 8.1, Skadar's 8.6, Garda's 12.5
SEA_MIN_SAMPLES = 50000          # water pieces this big are seas (the open sea, the Baltic and the Black Sea: the
                                 # causeways part them), never land whatever their coast
ELEV_SUPER = 3                   # elevation averaged over this many x this many points a sample
SUPER = 2                        # the land mask is drawn this many times finer, for a smooth coast


def game_height(h: np.ndarray) -> np.ndarray:
    """Game metres over the sea for real metres over the sea (land), before the scale split."""
    return PEAK_M * (np.maximum(h, 0.0) / PEAK_REAL) ** GAMMA


def sea_depth(d: np.ndarray) -> np.ndarray:
    """Game metres under the sea for real metres under it (d >= 0)."""
    return np.clip(SHORE_DEPTH_M + (SEA_DEPTH_M - SHORE_DEPTH_M) * np.sqrt(np.maximum(d, 0.0) / 3000.0),
                   SHORE_DEPTH_M, SEA_DEPTH_M)


def real_elevation(cols: int = COLS, rows: int = ROWS) -> np.ndarray:
    """Real metres (sea floor negative, float32, north row first), averaged over each sample (ELEV_SUPER)."""
    return elevation.averaged(geo.Grid(cols, rows), ELEV_SUPER)


def causeway_lines() -> list[tuple[str, np.ndarray, float]]:
    out = []
    for name, pts, width_km in C.CAUSEWAYS:
        a = np.asarray(pts, dtype=float)
        x, y = P.lonlat_to_map(a[:, 0], a[:, 1])
        out.append((name, np.stack([x, y], axis=1), width_km))
    return out


def land_fraction(cols: int, rows: int, lakes_as_land: bool = False) -> np.ndarray:
    """How much of each pixel is land (0..1): Natural Earth's land, minus its lakes, plus the causeways."""
    g = geo.Grid(cols * SUPER, rows * SUPER)
    img = geo.fill_polygons(g, [p for f in geo.load("ne_10m_land") for p in geo.polygons(f)])
    if not lakes_as_land:
        lakes = [p for n in ("ne_10m_lakes", "ne_10m_lakes_europe") for f in geo.load(n) for p in geo.polygons(f)]
        geo.fill_polygons(g, [[poly[0]] for poly in lakes], 0, img=img)   # lake islands stay lake (small)
    africa = [p for f in geo.load(C.COUNTRIES) if f["properties"].get("ADM0_A3") in C.AFRICA
              for p in geo.polygons(f)]
    geo.fill_polygons(g, [[poly[0]] for poly in africa], 0, img=img)    # v2: no Africa on the map
    # v2: the causeways are chains of whole hexes of D-Day's lattice (hexplan.causeway_chains), a touch wider
    from . import ddaytiles as T, hexplan
    for _name, chain in hexplan.causeway_chains():
        geo.fill_polygons(g, [[np.asarray(T.corners(*T.site(*k), r=T.HEX_RC * 1.15))] for k in chain], 1, img=img)
    a = np.asarray(img, dtype=np.float32) > 0
    return a.reshape(rows, SUPER, cols, SUPER).mean(axis=(1, 3))


def simplify_coast(frac: np.ndarray, smooth_px: int, min_island_km2: float, log=print) -> np.ndarray:
    """The coast made simpler for the movement graph's 16-bit room (every shore costs it circles: generator/
    nav_budget.py): the land opened and closed by `smooth_px` samples (skerries, fjords' fingers and spits a few
    samples wide go), and every island under `min_island_km2` real km² made sea (no ground unit could reach it: the
    build leaves cut-off ground out of the movement anyway). Islands joined by a causeway count as the mainland."""
    land = frac >= 0.5
    new = land.copy()
    if smooth_px:
        st = np.ones((2 * smooth_px + 1, 2 * smooth_px + 1), bool)
        new = ndimage.binary_closing(ndimage.binary_opening(new, st), st)
    lab, n = ndimage.label(new, np.ones((3, 3), bool))
    if n:
        sizes = ndimage.sum(new, lab, range(1, n + 1))
        px_km2 = ((C.MAP_W / C.M) / frac.shape[1] / 1000.0) ** 2 * C.SCALE ** 2
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes * px_km2 >= min_island_km2
        keep[1 + int(np.argmax(sizes))] = True
        new = keep[lab]
    out = frac.copy()
    out[land & ~new] = 0.0
    out[~land & new] = 1.0
    log(f"coast: {int((land & ~new).sum()):,} samples of land made sea, {int((~land & new).sum()):,} of sea made land "
        f"(islands under {min_island_km2:g} km² dropped, smoothed by {smooth_px})")
    return out


def split_scales(g: np.ndarray, land: np.ndarray) -> np.ndarray:
    """The relief's broad form (over BASE_SIGMA samples, the water counted as 0) at its whole height, and DETAIL of
    what is finer than that (the water samples come out as 0.7 of the broad form there: only the land's are used)."""
    on = np.where(land, g, 0.0)
    b = ndimage.gaussian_filter(on, BASE_SIGMA)
    return b + DETAIL * (on - b)


def lake_names(lab: np.ndarray) -> dict[int, str]:
    """The Natural Earth name of each piece of `lab` (labelled water, north row first) that one of its lakes covers
    most of (only for the log)."""
    rows, cols = lab.shape
    img = Image.new("I", (cols, rows), 0)
    names = [""]
    for n in ("ne_10m_lakes", "ne_10m_lakes_europe"):
        for f in geo.load(n):
            polys = geo.polygons(f)
            if polys:
                names.append(f["properties"].get("name") or f["properties"].get("name_en") or "")
                geo.fill_polygons(geo.Grid(cols, rows), [[p[0]] for p in polys], len(names) - 1, img=img)
    idx = np.asarray(img, np.int64)
    m = (lab > 0) & (idx > 0)
    key, cnt = np.unique(lab[m].astype(np.int64) * len(names) + idx[m], return_counts=True)
    best = {}
    for k, c in zip(key, cnt):
        piece, i = divmod(int(k), len(names))
        if c > best.get(piece, (0, ""))[0] and names[i]:
            best[piece] = (int(c), names[i])
    return {p: nm for p, (_c, nm) in best.items()}


def fill_smooth(z: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """`z` with the samples of `hole` replaced by the smoothest surface that meets z round them (Laplace's equation,
    solved sparse): a lake made land gets the ground its shores give it, without a step, a pit or a flat."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    rr, cc = np.nonzero(hole)
    n = len(rr)
    out = np.array(z, dtype=np.float64)
    if not n:
        return out
    rows, cols = hole.shape
    num = np.full(hole.shape, -1, np.int64)
    num[rr, cc] = np.arange(n)
    diag, rhs = np.zeros(n), np.zeros(n)
    ai, aj = [], []
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < rows) & (c2 >= 0) & (c2 < cols)      # off the map: no neighbour (the slope there 0)
        i = np.nonzero(ok)[0]
        j = num[r2[ok], c2[ok]]
        diag[i] += 1.0
        ai.append(i[j >= 0])
        aj.append(j[j >= 0])
        np.add.at(rhs, i[j < 0], out[r2[ok][j < 0], c2[ok][j < 0]])
    ai, aj = np.concatenate(ai), np.concatenate(aj)
    a = coo_matrix((np.concatenate([diag, -np.ones(len(ai))]),
                    (np.concatenate([np.arange(n), ai]), np.concatenate([np.arange(n), aj]))), shape=(n, n))
    out[rr, cc] = spsolve(a.tocsr(), rhs)
    return out


def fill_high_lakes(frac: np.ndarray, g: np.ndarray, log=print) -> tuple[np.ndarray, np.ndarray, list, list]:
    """The water off the seas made land where its shore stands high: (the land fraction with it as land, `g` with its
    ground filled in smoothly from its shores (fill_smooth), the pieces kept as water, those made land: each
    (samples, shore m, name)).

    The seas are the water pieces (8 neighbours) of SEA_MIN_SAMPLES and more. Every other piece (a lake; a fjord's
    end or a lagoon the raster cut off from the sea) is measured by its shore: the land within SHORE_M of it, on the
    relief as split_scales gives it with every piece still water (what the shore ramp would have to bring down to
    it), its lower quarter. Over LAKE_SHORE_M it is land (the rivers through it run on through it, rivers.select);
    otherwise it stays water at the sea's level."""
    land = frac >= 0.5
    lab, n = ndimage.label(~land, np.ones((3, 3), bool))
    if not n:
        return frac, g, [], []
    size = np.bincount(lab.ravel(), minlength=n + 1)
    px = (C.MAP_W / C.M) / frac.shape[1]
    s = split_scales(g, land)
    # each shore sample's nearest water piece, and the lower quarter of each piece's shore heights
    d, (ir, ic) = ndimage.distance_transform_edt(land, return_indices=True)
    ring = land & (d * px <= SHORE_M)
    owner = lab[ir[ring], ic[ring]]
    vals = s[ring]
    order = np.argsort(owner, kind="stable")
    owner, vals = owner[order], vals[order]
    cut = np.nonzero(np.diff(owner))[0] + 1
    shore = np.zeros(n + 1)                   # (a piece with no land near it: 0, kept)
    for o, v in zip(owner[np.concatenate([[0], cut])] if len(owner) else (), np.split(vals, cut)):
        shore[o] = np.percentile(v, 25)
    piece = np.arange(n + 1)
    fill = (piece > 0) & (size < SEA_MIN_SAMPLES) & (shore > LAKE_SHORE_M)
    keep_ = (piece > 0) & (size < SEA_MIN_SAMPLES) & ~fill
    names = lake_names(lab)
    kept = sorted(((int(size[i]), float(shore[i]), names.get(i, "")) for i in np.nonzero(keep_)[0]), reverse=True)
    filled = sorted(((int(size[i]), float(shore[i]), names.get(i, "")) for i in np.nonzero(fill)[0]), reverse=True)
    hole = fill[lab]
    out = frac.copy()
    out[hole | (ndimage.binary_dilation(hole, np.ones((3, 3), bool)) & land)] = 1.0   # its shore's part-water too
    g = fill_smooth(g, hole)
    seas = int(((piece > 0) & (size >= SEA_MIN_SAMPLES)).sum())

    def few(items, k=14):
        return ", ".join(f"{nm} {sh:.1f} m" for _s, sh, nm in [x for x in items if x[2]][:k])
    log(f"lakes: {seas} seas; {len(kept)} pieces of water off them kept ({sum(k[0] for k in kept):,} samples: "
        f"{few(kept)} ...), {len(filled)} made land (shore over {LAKE_SHORE_M:g} m, {int(hole.sum()):,} samples: "
        f"{few(filled)} ...)")
    return out, g, kept, filled


def _cap_slopes(h: np.ndarray, step_m: float, deg: float) -> np.ndarray:
    """Every sample at most tan(deg) x its distance over each of its 8 neighbours (the diagonals sqrt 2 away): peaks
    come down, valleys stay. Exactly the lowest such surface under `h` (h's lower envelope under cones of that
    slope), in two raster passes, each row at once (a row's own run in a running minimum): the forward one takes
    the row above and the left, the backward one the row below and the right."""
    d = math.tan(math.radians(deg)) * step_m
    dd = d * math.sqrt(2.0)
    u = np.array(h, dtype=np.float64)
    rows, cols = u.shape
    ramp = np.arange(cols) * d

    def from_row(r, s):
        a = u[r]
        m = np.minimum(a, s + d)
        m[1:] = np.minimum(m[1:], s[:-1] + dd)
        m[:-1] = np.minimum(m[:-1], s[1:] + dd)
        return m

    for r in range(rows):
        a = u[r] if r == 0 else from_row(r, u[r - 1])
        u[r] = np.minimum.accumulate(a - ramp) + ramp                        # from the left
    for r in range(rows - 1, -1, -1):
        a = u[r] if r == rows - 1 else from_row(r, u[r + 1])
        u[r] = (np.minimum.accumulate((a + ramp)[::-1]) - ramp[::-1])[::-1]  # from the right
    return u


def make(cols: int = COLS, rows: int = ROWS, log=print, lakes_as_land: bool = False, real: np.ndarray | None = None):
    """(heights in game metres over the sea, north row first; the land fraction) on a cols x rows grid. `real`: the
    real elevation on that grid if already read (real_elevation)."""
    if real is None:
        real = real_elevation(cols, rows)
    real = np.asarray(real, dtype=np.float64)
    frac = land_fraction(cols, rows, lakes_as_land)
    frac = simplify_coast(frac, C.COAST_SMOOTH_PX, C.COAST_MIN_ISLAND_KM2, log)
    g = game_height(real)
    frac, g, _kept, _filled = fill_high_lakes(frac, g, log)
    land = frac >= 0.5
    step_m = (C.MAP_W / C.M) / cols
    on = split_scales(g, land)
    # down to the shore over its last SHORE_M (the water: the sea and the lakes kept)
    t = np.clip(ndimage.distance_transform_edt(land) * step_m / SHORE_M, 0.0, 1.0)
    on = LAND_MIN_M + (on - LAND_MIN_M) * (t * t * (3 - 2 * t))
    on = np.maximum(on, LAND_MIN_M)
    # under the sea: the bathymetry compressed; land Natural Earth calls sea keeps the shore depth at least
    under = -sea_depth(-np.minimum(real, 0.0))
    h = np.where(land, on, under)
    h = ndimage.gaussian_filter(h, SMOOTH_PRE)
    capped = _cap_slopes(h, step_m, MAX_SLOPE_DEG)
    binds = float(((h - capped) > 0.3)[land].mean())
    h = ndimage.gaussian_filter(capped, SMOOTH_POST)
    # the coast kept where the land is: blended by the land fraction, land never under LAND_MIN_M, sea never above
    # -SHORE_DEPTH_M (smoothing must not move the coastline). Only by the water: a land sample whose bit of water
    # isn't beside it (a pond under half a sample, the shore of a lake made land) would be a pit halfway down to the
    # sea floor, up to 51 m deep in the hills
    t = np.clip((frac - 0.25) / 0.5, 0.0, 1.0)
    t = t * t * (3 - 2 * t)
    h = np.where(land, np.maximum(h, LAND_MIN_M), np.minimum(h, -SHORE_DEPTH_M))
    coast = (frac > 0.0) & (frac < 1.0) & ndimage.binary_dilation(~land, np.ones((3, 3), bool))
    h = np.where(coast, (1 - t) * np.minimum(h, -SHORE_DEPTH_M) + t * np.maximum(h, LAND_MIN_M), h)
    log(f"relief: {cols} x {rows} samples ({step_m:.1f} game m), land {land.mean():.1%}, "
        f"heights {h.min():.1f} .. {h.max():.1f} m over the sea; the slope cap ({MAX_SLOPE_DEG:g} degrees) took "
        f"over 0.3 m off {binds:.1%} of the land")
    return h.astype(np.float32), frac


def heightmap_png(h: np.ndarray, path) -> tuple[float, float]:
    """Writes the 16-bit heightmap (rows from the south); returns its lowest and highest game metres."""
    lo, hi = float(h.min()), float(h.max())
    q = np.round((h - lo) / (hi - lo) * 65535.0).astype(">u2")[::-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png16(q))
    return lo, hi


def png16(q: np.ndarray) -> bytes:
    """A 16-bit greyscale PNG of big-endian samples (rusemod.png.grey16_bytes, the engine's own writer)."""
    from rusemod.png import grey16_bytes
    q = np.ascontiguousarray(q.astype(">u2"))
    return grey16_bytes(q.shape[1], q.shape[0], q.tobytes())
