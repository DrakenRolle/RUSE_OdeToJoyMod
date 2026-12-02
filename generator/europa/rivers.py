"""Europe's big rivers as real water, the way D-Day's own rivers are (research 2026-11-07, docs/v2-design.md):
32 m wide (D-Day's median 31 m; the Danube and the Volga 38 m), the water 2 m under the banks, a bed 7.5 m deep
with a flat floor from 6 m in, a levee 12 m wide, the level stepping down the river; drawn as `line` water strokes
with block = false and kept from ground units by a chain of movement blocks, crossed only by the bridges the build
puts where a road crosses.

The rivers: Natural Earth's scalerank <= 5 and the named scalerank-6 ones (RIVERS_6), without delta branches. Small
rivers aren't drawn at all (design decision, 2026-11-07). Natural Earth splits a river into several features: those
whose ends meet are joined into one line first, oriented as a whole, so the level falls over the whole river, and only a
river that really reaches the sea or a lake comes down to the sea's level at its end (the code review, 2026-11-07:
every piece's end had been taken for a mouth, which left pits mid-river and steps up downstream). The line's
stretches over the water (through a lake, out into the sea) carry the river's movement blocks on, so units can't walk
round its end through the shallow water seablocks leaves open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import config as C
from . import geo

RIVERS_6 = ("Rhône", "Rhone", "Po", "Duero", "Douro", "Don", "Dniester", "Dnister", "Garonne")
SKIP = ("Al Furat", "Lek", "Nederrijn", "IJssel", "Borcea", "Bratul", "Sfântu", "Sfintu", "Soroksári Duna",
        "Ferenc csatorna", "Firat", "Euphrates", "Jordan", "Dicle", "Tigris", "Nile")
# one river under two names in Natural Earth (its pieces are joined like those of one name)
SAME = {"Rhine": "Rhein", "Tagus": "Tajo", "Dnepre": "Dnieper", "Donau": "Danube", "Dunarea": "Danube",
        "Rhone": "Rhône", "Douro": "Duero", "Dnister": "Dniester"}
WIDE = ("Danube", "Donau", "Dunarea", "Volga")
WIDTH_M, WIDE_M = 32.0, 38.0
BANK_DROP_M = 2.0           # the water under the lower bank
BED_M = 7.5                 # the floor under the water
SHELF_M = 6.0               # the bed slopes up to the shore over this
LEVEE_M = 12.0              # ground at least BANK_DROP over the water this far past the shore
BLEND_M = 25.0              # back to the natural ground by this far past the shore
STEP_M = 5.0                # the centre line resampled this far apart
STROKE_M = 180.0            # a water stroke covers at most this much of a river
STROKE_DROP_M = 0.3         # ... and ends where the level has fallen more than this since its first point (a stroke's
                            # water is flat: over a bigger fall the bed's upstream part stood dry, the code review)
STROKE_MIN = 1              # ... but takes at least this many steps (more: fewer strokes, but the water deeper under
                            # the banks where the level falls fast; 4 steps left 1,861 strokes, the water up to 20 m
                            # under its levels there)
CHORD_M = 5.0               # ... and ends before the river leaves the straight line it's drawn along by more than
                            # this: its water (half width + 6 m round that line) then holds the whole bed, and stays
                            # inside the levee (180 m strokes had missed the river by up to 69 m in its bends)
STROKE_PAST_M = 6.0         # a stroke's water reaches this far past the river's half width
BLOCK_M = 18.5              # movement blocks: this radius, this far apart, along the centre line
MIN_LEN_M = 400.0           # shorter pieces (cut by the coast or a lake) aren't rivers on the map
JOIN_M = 10.0               # piece ends of one river this close are one line (the features' ends, resampled, ~4-7 m)
LINK_M = 400.0              # ends of two lines of one river this far apart (Natural Earth leaves a gap): movement
                            # blocks along the straight line between them
PAST_M = 40.0               # a river reaches the sea or a lake when the point this far past its end isn't land
NEAR_M = 20.0               # ... or water lies this close to its end
RAMP_M = 150.0              # ... and its level comes down to the sea's over its last this much
HOLD_M = 1.0                # a river's water this much over the sea's gets its levee in the sea or a lake too (less: a
                            # thin slab of water over the lake looks better than a wall in it)
OUTFLOW_M = 3000.0          # a mouth's blocks go on out over the water to the sea's own blocks, this far at most
OVERLAND_M = 300.0          # ... over land no wider than this between waters (a spit, a sandbar, a river's end
                            # short of the coast: the Loire's, the Tajo's), never over wider land
ROAD_CLEAR_M = 5.0          # those blocks off a river's own line keep this clear of a road (no bridge stands there)


@dataclass
class River:
    name: str
    pts: np.ndarray          # (n, 2) map units, upstream to downstream, STEP_M apart
    width_m: float
    level: np.ndarray | None = None    # game metres over the sea, per point: its water stroke's (carve)
    mouth: bool = False      # it ends in the sea or a lake: the point PAST_M past its last point isn't land (or one
                             # beside that, or water within NEAR_M, or its line goes on into the water: _past, select)
    head_wet: bool = False   # it starts out of the sea or a lake (the same, before its first point)
    spans: list | None = None          # [(k, e, level)]: its water strokes, points k..e (carve, stroke_spans)
    links: np.ndarray | None = None    # (m, 2) map units: points every STEP_M on the straight lines from its ends to
                                       # near ends (JOIN_M..LINK_M) of rivers of the same name on other lines
    mouth_out: np.ndarray | None = None   # (m, 2): BLOCK_M apart past its end, along its line over the water (to the
                                          # next river on it, or the line's end) and straight on (_outflow)
    head_out: np.ndarray | None = None    # (m, 2): the same back from its start


def _chaikin(p: np.ndarray, rounds: int = 2) -> np.ndarray:
    for _ in range(rounds):
        if len(p) < 3:
            return p
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * (len(p) - 1), 2))
        mid[0::2], mid[1::2] = q, r
        p = np.vstack([p[:1], mid, p[-1:]])
    return p


def _resample(p: np.ndarray, step: float) -> np.ndarray:
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= step:
        return p
    s = np.arange(0.0, cum[-1], step)
    return np.stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])], axis=1)


def _key(name: str) -> str:
    return SAME.get(name, name)


def _sampler(a: np.ndarray):
    """a[sample under (x, y)] for map-unit points (clamped to the map), `a` north row first over the map."""
    rows, cols = a.shape

    def at(q):
        q = np.asarray(q, float).reshape(-1, 2)
        r = np.clip((q[:, 1] / C.MAP_H * rows).astype(int), 0, rows - 1)
        c = np.clip((q[:, 0] / C.MAP_W * cols).astype(int), 0, cols - 1)
        return a[r, c]
    return at


def _ahead(p: np.ndarray, end: bool) -> tuple[np.ndarray, np.ndarray]:
    """The line's last point (its first, `end` false) and the way on out of it, along its last ~20 m."""
    m = min(4, len(p) - 1)
    a, b = (p[-1 - m], p[-1]) if end else (p[m], p[0])
    d = b - a
    return b, d / max(float(np.hypot(*d)), 1e-9)


def _on_map(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float).reshape(-1, 2)
    return (q[:, 0] > 0.0) & (q[:, 0] < C.MAP_W) & (q[:, 1] > 0.0) & (q[:, 1] < C.MAP_H)


def _past(p: np.ndarray, land_at, end: bool) -> bool:
    """Whether the line's last point (its first, `end` false) reaches the sea or a lake: the point PAST_M past it,
    along its last ~20 m or 40 degrees to either side of that, or one within NEAR_M of it, is not land and on the map
    (a river leaving the map doesn't end there). The sides and the near water count since a lake beside a river's end
    is where it goes (the Tajo, the Dniester): ending above it, its water hung over the lake or stood behind a wall."""
    b, d = _ahead(p, end)
    q = []
    for a in (0.0, 40.0, -40.0):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        q.append(b + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]) * PAST_M * C.M)
    # ... or water touching the end itself, all round it (the line stopped at it)
    for r in (0.25 * NEAR_M, 0.5 * NEAR_M, 0.75 * NEAR_M, NEAR_M):
        q += [b + np.array([math.cos(a), math.sin(a)]) * r * C.M
              for a in np.linspace(0.0, 2 * math.pi, 24, endpoint=False)]
    q = np.asarray(q)
    return bool(np.any(_on_map(q) & ~land_at(q).astype(bool)))


def _outflow(p: np.ndarray, land_at, end: bool) -> np.ndarray:
    """Block centres BLOCK_M apart straight on past the line's last point (before its first, `end` false) over the
    water: through the shore (its first ~55 m, which needn't be water yet) and over land up to OVERLAND_M across with
    water beyond it, up to the first wider land, OUTFLOW_M at most, on the map; ending on water. Never on over the land
    beyond: a straight line past a lake's mouth had run 3 km over the land on its far side."""
    b, d = _ahead(p, end)
    s = np.arange(1, int(OUTFLOW_M / STEP_M) + 1) * STEP_M * C.M      # tested every STEP_M
    q = b + d * s[:, None]
    on = _on_map(q)
    q = q if on.all() else q[:int(np.argmin(on))]
    wet = ~land_at(q).astype(bool) if len(q) else np.zeros(0, bool)
    shore, spit = int(3 * BLOCK_M / STEP_M), int(OVERLAND_M / STEP_M)
    if not wet[:shore].any():
        return np.empty((0, 2))
    stop, run = len(q), 0
    for k in range(shore, len(q)):
        run = 0 if wet[k] else run + 1
        if run > spit:
            stop = k - run + 1
            break
    while stop > 0 and not wet[stop - 1]:
        stop -= 1                                # it ends over the water, not on the land it gave up at
    every = max(1, int(round(BLOCK_M / STEP_M)))
    return q[:stop][every - 1::every]


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """The share of the shorter line's points within 40 m of the other: a copy of the same river, not its next piece."""
    from scipy.spatial import cKDTree
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    d, _ = cKDTree(l).query(s)
    return float(np.mean(d < 40.0 * C.M))


def _join(runs: list[tuple[str, np.ndarray]]) -> list[tuple[str, np.ndarray]]:
    """Pieces of one river (`_key`) whose ends meet within JOIN_M, either way round, joined into one line, the
    nearest ends first; never a piece that runs alongside the other (a second copy of the river)."""
    runs = list(runs)
    banned = set()                       # pairs (i, j) of runs, i < j, that lie alongside each other
    while len(runs) >= 2:
        ends = np.array([p[e] for _, p in runs for e in (0, -1)], float)
        keys = np.array([_key(n) for n, _ in runs for _ in (0, 1)])
        d = np.hypot(ends[:, None, 0] - ends[None, :, 0], ends[:, None, 1] - ends[None, :, 1])
        own = np.arange(len(ends)) // 2
        d[(own[:, None] == own[None, :]) | (keys[:, None] != keys[None, :])] = np.inf
        for a, b in banned:
            d[2 * a:2 * a + 2, 2 * b:2 * b + 2] = d[2 * b:2 * b + 2, 2 * a:2 * a + 2] = np.inf
        u, v = np.unravel_index(int(np.argmin(d)), d.shape)
        if not d[u, v] <= JOIN_M * C.M:
            break
        i, j = sorted((int(own[u]), int(own[v])))
        ei, ej = (u, v) if own[u] == i else (v, u)
        a, b = runs[i][1], runs[j][1]
        if _overlap(a, b) > 0.2:
            banned.add((i, j))
            continue
        if ei % 2 == 0:
            a = a[::-1]                  # its meeting end last
        if ej % 2 == 1:
            b = b[::-1]                  # its meeting end first
        runs[i] = (runs[i][0], np.vstack([a, b]))
        del runs[j]
        # run i is a new line now (asked again), j is gone, the runs after j move up one
        banned = {(x - (x > j), y - (y > j)) for x, y in banned if not {x, y} & {i, j}}
    return runs


def _runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """The runs (k, e, value) of equal values in a 1-d bool array, e exclusive."""
    if not len(mask):
        return []
    cut = np.nonzero(mask[1:] != mask[:-1])[0] + 1
    ks = np.concatenate([[0], cut])
    es = np.concatenate([cut, [len(mask)]])
    return [(int(k), int(e), bool(mask[k])) for k, e in zip(ks, es)]


def _every_block(q: np.ndarray) -> np.ndarray:
    """Points STEP_M apart thinned to one every BLOCK_M (the first a block's step in)."""
    every = max(1, int(round(BLOCK_M / STEP_M)))
    return np.asarray(q, float).reshape(-1, 2)[every - 1::every]


def select(land: np.ndarray, height_m: np.ndarray, log=print) -> list[River]:
    """The rivers worth drawing, on land (north row first rasters over the map), smoothed. Natural Earth's pieces of
    one river are joined into one line first, through the lakes and out into the sea as it draws them; the line is
    oriented downstream as a whole (toward its lower end, or toward the end out in the water when both are about as
    high); each stretch of it on land is a river; its stretches over the water are kept for the blocks."""
    land_at, height_at = _sampler(land), _sampler(height_m)
    lines = []
    for name in ("ne_10m_rivers_lake_centerlines", "ne_10m_rivers_europe"):
        for f in geo.load(name):
            p = f["properties"]
            sr = p.get("scalerank", 12) or 12
            nm = p.get("name_en") or p.get("name") or ""
            if sr > 6 or (sr == 6 and nm not in RIVERS_6) or any(s in nm for s in SKIP) or not nm:
                continue
            for ln in geo.lines(f):
                for run in geo.clip_to_map(ln):
                    run = _resample(_chaikin(geo.simplify(run, 3.0 * C.M)), STEP_M * C.M)
                    if len(run) >= 2:
                        lines.append((nm, run))
    n_features = len(lines)
    lines = _join(lines)
    out, line_of = [], []
    n_out = 0
    for li, (nm, line) in enumerate(lines):
        line = _resample(line, STEP_M * C.M)
        dry = land_at(line).astype(bool)
        # water the line crosses within JOIN_M (a channel, a corner of a lake) doesn't part the river
        for k, e, v in _runs(dry):
            if not v and k > 0 and e < len(dry) and (e - k) * STEP_M <= JOIN_M:
                dry[k:e] = True
        pieces = [(k, e) for k, e, v in _runs(dry) if v and (e - k) * STEP_M >= MIN_LEN_M]
        if not pieces:
            continue
        # downstream: the lower end, over the first and last ~150 m of its rivers (a single sample is noise); when
        # they're within a metre, the end out in the water (the sea, a lake) if only one is
        n0 = min(30, max(1, (pieces[0][1] - pieces[0][0]) // 4))
        n1 = min(30, max(1, (pieces[-1][1] - pieces[-1][0]) // 4))
        z0 = float(height_at(line[pieces[0][0]:pieces[0][0] + n0]).mean())
        z1 = float(height_at(line[pieces[-1][1] - n1:pieces[-1][1]]).mean())
        wet0 = _past(line[pieces[0][0]:pieces[0][1]], land_at, False) or pieces[0][0] > 0
        wet1 = _past(line[pieces[-1][0]:pieces[-1][1]], land_at, True) or pieces[-1][1] < len(line)
        down = z1 <= z0 if abs(z1 - z0) > 1.0 or wet0 == wet1 else wet1
        if not down:
            line = line[::-1]
            pieces = [(len(line) - e, len(line) - k) for k, e in reversed(pieces)]
        w = WIDE_M if any(x in nm for x in WIDE) else WIDTH_M
        for i, (k, e) in enumerate(pieces):
            pts = line[k:e]
            # its line going on into the water (more than JOIN_M of it) is reaching the sea or a lake too, however
            # small the water (a reservoir in the mask is the sea's level: the Tajo's ended 19.6 m over one)
            rv = River(nm, pts, w, mouth=e < len(line) or _past(pts, land_at, True),
                       head_wet=k > 0 or _past(pts, land_at, False))
            # its blocks' way on: along the line to the next river on it (through the lake, over a piece too short
            # to draw), or to the line's end and straight on from that over the water; and the same back
            nk = pieces[i + 1][0] if i + 1 < len(pieces) else len(line)
            on = [_every_block(line[e:nk])]
            if nk == len(line) and rv.mouth:
                on.append(_outflow(line, land_at, True))
            pe = pieces[i - 1][1] if i > 0 else 0
            back = [_every_block(line[pe:k][::-1])]
            if pe == 0 and rv.head_wet:
                back.append(_outflow(line, land_at, False))
            on, back = np.vstack(on), np.vstack(back)
            rv.mouth_out = on if len(on) else None
            rv.head_out = back if len(back) else None
            n_out += len(on) + len(back)
            out.append(rv)
            line_of.append(li)
    # the ends of pieces of one river on different lines (Natural Earth leaves a gap): blocks along the straight line
    # between them, the nearest pair of ends of two pieces, over land and water (seablocks leaves a lake's water open
    # within SURF_M of its shore, and all of a lake narrower than 2 x SMOOTH_M)
    n_links = n_dry = 0
    for i, a in enumerate(out):
        for j in range(i + 1, len(out)):
            b = out[j]
            if _key(a.name) != _key(b.name) or line_of[i] == line_of[j]:
                continue
            d, u, v = min((float(np.hypot(*(a.pts[u] - b.pts[v]))), u, v) for u in (0, -1) for v in (0, -1))
            if not JOIN_M * C.M < d <= LINK_M * C.M:
                continue
            n = max(2, int(d / (STEP_M * C.M)))
            t = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
            q = a.pts[u] + t * (b.pts[v] - a.pts[u])
            n_dry += int(land_at(q).sum())
            a.links = q if a.links is None else np.vstack([a.links, q])
            n_links += 1
    log(f"rivers: {len(out)} rivers on {len(set(line_of))} lines ({n_features} Natural Earth pieces joined into "
        f"{len(lines)}), {sum(len(r.pts) for r in out) * STEP_M / 1000:.0f} game km, {sum(r.mouth for r in out)} "
        f"reaching the sea or a lake; {n_out:,} blocks' places on their courses over the water; {n_links} gaps "
        f"between lines of one river closed ({n_dry * STEP_M:.0f} m of them over land) "
        f"({', '.join(sorted({r.name for r in out})[:20])} ...)")
    return out


def stroke_spans(level: np.ndarray, pts: np.ndarray) -> list[tuple[int, int, float]]:
    """A river's water strokes, (k, e, level): points k..e of `pts` (map units), each over at most STROKE_M, ending
    where the level has fallen more than STROKE_DROP_M since its first point (after STROKE_MIN steps at least) or
    before the river leaves the straight line from its first point by more than CHORD_M; one ends where the next
    starts. A stroke's water is flat, at its stretch's lowest level (its last point's: the levels never rise
    downstream). carve() cuts the beds under the strokes and water_strokes() draws them, both from these."""
    per = max(1, int(STROKE_M / STEP_M))
    n = len(level)
    q = np.asarray(pts, float) / C.M
    out, k = [], 0
    while k < n - 1:
        e = k + 1
        while e < min(n - 1, k + per):
            nx = e + 1
            if nx - k > STROKE_MIN and level[k] - level[nx] > STROKE_DROP_M + 1e-6:
                break
            a, s = q[k], q[nx] - q[k]
            t = np.clip(((q[k:nx + 1] - a) @ s) / max(float(s @ s), 1e-12), 0.0, 1.0)
            if np.hypot(*(q[k:nx + 1] - a - t[:, None] * s).T).max() > CHORD_M:
                break
            e = nx
        out.append((k, e, float(level[e])))
        k = e
    return out


def _stroke_list(rivers: list[River]) -> list[tuple[float, float, float, float, float, float]]:
    """Every river's water strokes in the order they're drawn, (x1, y1, x2, y2, radius map units, level m): the
    narrow rivers first, each from upstream, so where two overlap the later one's water holds (rusemod.water: each
    stroke sets the level inside it, in order), and downstream that is the lower one."""
    out = []
    for rv in sorted(rivers, key=lambda r: r.width_m):
        p = rv.pts
        spans = rv.spans if rv.spans is not None else stroke_spans(rv.level, p)
        r = (rv.width_m / 2 + STROKE_PAST_M) * C.M
        for k, e, lv in spans:
            out.append((float(p[k, 0]), float(p[k, 1]), float(p[e, 0]), float(p[e, 1]), r, float(lv)))
    return out


def water_surface(rivers: list[River], shape: tuple[int, int]) -> np.ndarray:
    """The rivers' water level (game metres) on a north-row-first raster of the map as the strokes draw it, the last
    stroke over a sample holding; NaN where no river stroke reaches."""
    rows, cols = shape
    wl = np.full(shape, np.nan, np.float32)
    for x1, y1, x2, y2, r, lv in _stroke_list(rivers):
        c0 = max(0, int((min(x1, x2) - r) / C.MAP_W * cols))
        c1 = min(cols, int((max(x1, x2) + r) / C.MAP_W * cols) + 2)
        r0 = max(0, int((min(y1, y2) - r) / C.MAP_H * rows))
        r1 = min(rows, int((max(y1, y2) + r) / C.MAP_H * rows) + 2)
        if c0 >= c1 or r0 >= r1:
            continue
        gx = (np.arange(c0, c1) + 0.5) / cols * C.MAP_W
        gy = (np.arange(r0, r1) + 0.5) / rows * C.MAP_H
        ox, oy = gx[None, :] - x1, gy[:, None] - y1
        sx, sy = x2 - x1, y2 - y1
        ll = sx * sx + sy * sy
        t = np.clip((ox * sx + oy * sy) / ll, 0.0, 1.0) if ll > 0 else np.zeros_like(ox * oy)
        inside = (ox - sx * t) ** 2 + (oy - sy * t) ** 2 < r * r
        wl[r0:r1, c0:c1][inside] = lv
    return wl


def carve(rivers: list[River], h: np.ndarray, land: np.ndarray, sea_level_m: float = 0.0) -> None:
    """The water levels set (never rising downstream, constant along each water stroke) and the beds cut into `h`
    (game metres over the sea, north row first over the map), D-Day's profile. `land`: the land mask (the sea and the
    lakes false); no levee is raised off it or under the sea's level, so no bar closes a mouth."""
    rows, cols = h.shape
    px = (C.MAP_W / C.M) / cols                      # game metres a sample
    h_at = _sampler(h)
    for rv in rivers:
        p = rv.pts
        half = rv.width_m / 2
        # the bank on either side, the lower of the two, never rising downstream
        d = np.diff(p, axis=0, prepend=p[:1] - (p[1:2] - p[:1]))
        nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
        nrm /= np.maximum(np.hypot(*nrm.T), 1e-9)[:, None]
        off = (half + 12.0) * C.M
        bank = np.minimum(h_at(p + off * nrm), h_at(p - off * nrm)).astype(np.float64)
        bank = np.minimum.accumulate(np.maximum(bank, sea_level_m + BANK_DROP_M + 0.2))
        level = np.round((bank - BANK_DROP_M) * 10) / 10
        # a mouth: down to the sea over its last RAMP_M (only there: elsewhere a piece's end is no shore)
        n_m = int(RAMP_M / STEP_M)
        if rv.mouth and len(level) > n_m:
            t = np.linspace(0, 1, n_m)
            level[-n_m:] = level[-n_m] * (1 - t) + max(sea_level_m, 0.05) * t
        level = np.minimum.accumulate(level)
        # each water stroke's level over its whole stretch, before the beds are cut to it
        rv.spans = stroke_spans(level, p)
        flat = np.full(len(level), float(level[-1]))
        for k, e, lv in rv.spans:
            flat[k:e] = lv                           # a stroke's end point is the next one's (drawn after it)
        rv.level = flat
    if not rivers:
        return
    # the water as the strokes will draw it: where two overlap the later (lower) one holds, so a bed is cut under
    # that, not only under its own stroke's level
    wl = water_surface(rivers, h.shape)
    # the segments: from each point to the next of the same river, each at its stroke's level
    pts = np.concatenate([rv.pts for rv in rivers]) / C.M          # game metres
    owner = np.concatenate([np.full(len(rv.pts), i) for i, rv in enumerate(rivers)])
    lev = np.concatenate([rv.level for rv in rivers])
    half = np.concatenate([np.full(len(rv.pts), rv.width_m / 2) for rv in rivers])
    seg_ok = np.append(owner[:-1] == owner[1:], False)              # segment j: point j to j + 1
    a_pt, b_pt = pts, np.vstack([pts[1:], pts[-1:]])
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    reach = WIDE_M / 2 + BLEND_M + 1.0
    xs = (np.arange(cols) + 0.5) * px
    for band in range(0, rows, 256):                   # in bands of rows, to keep the memory small
        r1 = min(rows, band + 256)
        ys = (np.arange(band, r1) + 0.5) * px
        gx, gy = np.meshgrid(xs, ys)
        q = np.stack([gx.ravel(), gy.ravel()], axis=1)
        # the samples near a river, and for each the nearest segment (beside one of its 4 nearest points)
        d1, _ = tree.query(q, distance_upper_bound=reach + STEP_M)
        near = np.nonzero(np.isfinite(d1))[0]
        if not len(near):
            continue
        qn = q[near]
        _, idx = tree.query(qn, k=4)
        best_d = np.full(len(qn), np.inf)
        best_j = np.zeros(len(qn), int)
        for c in range(idx.shape[1]):
            for j in (idx[:, c] - 1, idx[:, c]):
                ok = (j >= 0) & (j < len(pts)) & seg_ok[np.clip(j, 0, len(pts) - 1)]
                jj = np.clip(j, 0, len(pts) - 1)
                a, s = a_pt[jj], b_pt[jj] - a_pt[jj]
                ll = np.maximum((s * s).sum(axis=1), 1e-12)
                t = np.clip(((qn - a) * s).sum(axis=1) / ll, 0.0, 1.0)
                dd = np.hypot(*(qn - a - t[:, None] * s).T)
                dd = np.where(ok, dd, np.inf)
                better = dd < best_d
                best_d, best_j = np.where(better, dd, best_d), np.where(better, jj, best_j)
        keep = best_d <= reach
        near, d, j = near[keep], best_d[keep], best_j[keep]
        if not len(near):
            continue
        hw = half[j]
        drawn = wl[band:r1].reshape(-1)[near].astype(np.float64)
        Lb = np.fmin(lev[j], drawn)                  # the bed under the water drawn there, and under its stroke's
        Ll = np.fmax(lev[j], drawn)                  # the levee over both
        blk = h[band:r1].reshape(-1).copy()
        cur = blk[near].astype(np.float64)
        # where the ground is the sea's or a lake's (off the land, or under the sea's level) no levee: by a mouth it
        # was a dam between the river and the sea; but where the river's water stands well over the sea's (a river
        # starting by a lake, ending beside one) the levee holds it, or it hung over the lake as a slab of water
        dry = (land[band:r1].reshape(-1)[near] & (cur >= sea_level_m)) | (Ll > sea_level_m + HOLD_M)
        bed = Lb - BED_M
        new = cur.copy()
        # the bed: only ever lowered (a deeper bottom, the sea's at a mouth, stays)
        floor = d <= hw - SHELF_M
        new = np.where(floor, np.minimum(cur, bed), new)
        slope = (d > hw - SHELF_M) & (d <= hw)
        t = (d - (hw - SHELF_M)) / SHELF_M
        new = np.where(slope, np.minimum(cur, bed + (Lb - 0.4 - bed) * t), new)
        # the levee and its blend back to the ground: on dry land only, never across the water at a mouth
        levee = dry & (d > hw) & (d <= hw + LEVEE_M)
        new = np.where(levee, np.maximum(cur, Ll + BANK_DROP_M), new)
        blend = dry & (d > hw + LEVEE_M) & (d <= hw + BLEND_M)
        w = (d - (hw + LEVEE_M)) / (BLEND_M - LEVEE_M)
        new = np.where(blend, (1 - w) * np.maximum(cur, Ll + BANK_DROP_M) + w * cur, new)
        blk[near] = new
        h[band:r1] = blk.reshape(r1 - band, cols)


def water_strokes(rivers: list[River], sea_z: float) -> list:
    """`line` water strokes along each river (block = false: the movement blocks are the mod's own), one per
    stroke_spans() stretch at its level, in _stroke_list's order: the ones carve() cut the beds under."""
    from rusemod.brush import Stroke
    return [Stroke("water", x1, y1, r, shape="line", x2=x2, y2=y2, level=sea_z + lv * C.M, block=False)
            for x1, y1, x2, y2, r, lv in _stroke_list(rivers)]


def blocks(rivers: list[River], gaps: list[tuple[float, float]] = (), gap_m: float = 3.0, sea_zones=(),
           roads=()) -> list:
    """Movement blocks along every river: circles of BLOCK_M every BLOCK_M (all units). Past a mouth they go on over
    the water (River.mouth_out) up to the first that overlaps the sea's own blocks (`sea_zones`: circles (x, y, r) map
    units, as seablocks.circles gives them), and likewise back from a start out of a lake or the sea (head_out): the
    shallow water seablocks leaves open by a shore had let units walk round every mouth (the code review, 2026-11-07).
    Along River.links too: the gaps between pieces of one river. These, off a river's own line, have no bridge where a
    road crosses them: none comes within ROAD_CLEAR_M of `roads` (polylines, map units), so a road there stays open.
    `gaps` (points on the bridges' road lines, no block within `gap_m` of one) is no longer used by build_v2, which
    opens the bridges' decks after the blocks (a gap left open water beside the deck); kept for other callers."""
    from rusemod.nav import Block
    from scipy.spatial import cKDTree
    g = np.asarray(gaps, dtype=float).reshape(-1, 2)
    rp = [np.asarray(ln, float).reshape(-1, 2) for ln in roads]
    rp = [a + (b - a) * f for ln in rp for a, b in zip(ln[:-1], ln[1:])
          for f in np.linspace(0.0, 1.0, max(1, int(np.hypot(*(b - a)) / (2.0 * C.M))) + 1)]
    rtree = cKDTree(np.asarray(rp)) if rp else None
    zones = np.asarray(sea_zones, dtype=float).reshape(-1, 3)
    ztree = rmax = None
    if len(zones):
        ztree = cKDTree(zones[:, :2])
        rmax = float(zones[:, 2].max())
    every = max(1, int(round(BLOCK_M / STEP_M)))
    r_b = BLOCK_M * C.M
    out = []

    def put(x, y, off_river=False):
        if len(g) and np.min(np.hypot(g[:, 0] - x, g[:, 1] - y)) < (gap_m + BLOCK_M) * C.M:
            return
        if off_river and rtree is not None and rtree.query_ball_point((x, y), r_b + ROAD_CLEAR_M * C.M):
            return
        out.append(Block(float(x), float(y), r_b))

    cell = {}                                    # the outflow blocks placed so far, by BLOCK_M squares: (x, y, line)

    def placed(x, y, line) -> bool:
        i, j = int(x // r_b), int(y // r_b)
        return any(math.hypot(x - a, y - b) < r_b for di in (-1, 0, 1) for dj in (-1, 0, 1)
                   for a, b, other in cell.get((i + di, j + dj), ()) if other != line)

    def at_sea(x, y) -> bool:
        if ztree is None:
            return False
        cand = ztree.query_ball_point((x, y), rmax + r_b)
        return bool(cand) and bool(np.any(np.hypot(zones[cand, 0] - x, zones[cand, 1] - y) < zones[cand, 2] + r_b))

    lid = 0
    for rv in rivers:
        p = rv.pts
        for x, y in p[::every]:
            put(x, y)
        if (len(p) - 1) % every:
            put(*p[-1])                          # the chain reaches the river's very end
        for line in (rv.mouth_out, rv.head_out):
            lid += 1
            for x, y in (line if line is not None else ()):
                if placed(x, y, lid):
                    break                        # the blocks from the other end of the stretch (the next river's)
                put(x, y, True)
                cell.setdefault((int(x // r_b), int(y // r_b)), []).append((x, y, lid))
                if at_sea(x, y):
                    break
        if rv.links is not None:
            for x, y in rv.links[::every]:
                put(x, y, True)
    return out


def near_mask(rivers: list[River], rows: int, cols: int, extra_m: float = 0.0) -> np.ndarray:
    """Samples within a river's half width + `extra_m` of its centre line (north row first)."""
    img = np.zeros((rows, cols), bool)
    if not rivers:
        return img
    from PIL import Image, ImageDraw
    im = Image.new("L", (cols, rows), 0)
    dr = ImageDraw.Draw(im)
    px = (C.MAP_W / C.M) / cols
    for rv in rivers:
        w = max(1, int(round((rv.width_m + 2 * extra_m) / px)))
        dr.line([(x / C.MAP_W * cols, y / C.MAP_H * rows) for x, y in rv.pts], fill=1, width=w)
    return np.asarray(im) > 0
