"""The README's pictures of Ode to Joy, drawn only from the generator's own data: no game file, texture, model or
screenshot is read or shown.

    python render_images.py                       # writes docs/images/*.png
    python render_images.py --out some/folder     # ... somewhere else
    python render_images.py --only overview,banner

Run it from generator/ with the project's .venv, after `python build_v2.py` has made the map once. It reads:

  build/v2_plan.pkl, build/v2_rivers.pkl, build/v2_landfrac.npy, build/v2_height.npy, build/v2_elev.npy
      v2prep's groundwork: the hex plan, the big rivers, the land, the relief (open geodata);
  mod/OdeToJoy/maps/Europa/roads.toml, scenario.toml, places.toml and mod/OdeToJoy/text/*.csv
      the built map: its roads, HQs, depots, sectors and names;
  mod/OdeToJoy/maps/Europa/cover.png and cover.toml
      only for numbers: the shares of hiding and blocking ground in the legend of cover-hiding.png. The cover picture
      is laid out from D-Day's own cover under each tile, so it is never drawn.

The pictures (each PNG kept under ~800 KB):

  overview.png        the whole map from above: the hex plan by tile class, towns, roads, rivers, bridges, depots, HQs
  detail-central.png  Western and Central Europe closer up: towns and rivers named, every bridge drawn
  cover-hiding.png    a corner of the map twice: its hex plan, and what the build makes of each kind of hex (where
                      units hide, what is closed to vehicles, where buildings block sight), both from the hex plan
  relief-sectors.png  the relief (hill-shaded) with the sectors (countries and regions) named
  banner.png          a 1280 x 400 strip for the top of the README

The water crossings (bridges) are found as the R.U.S.E. 2.0 build finds them (rusemod.bridges.crossings: each run of
water along a road longer than 1,500 map units, sampled every 800), on the land and river rasters instead of the built
water mesh: the same 13 crossings the build logs.
"""
from __future__ import annotations

import argparse
import csv
import math
import pickle
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from europa import collision as CO
from europa import config as C
from europa import ddaytiles as T
from europa import hexplan as HP
from europa import rivers as RV                 # (and v2_rivers.pkl holds europa.rivers.River objects)
from europa.placement import TEAMS

T0 = time.time()
OUT = C.ROOT / "docs" / "images"
LIMIT = 790_000                  # bytes a picture may take at most (the README's budget: ~800 KB each)
SS = 2                           # supersampling: the map drawn this many times larger, then scaled down (smooth edges)

# --- colours (our own palette) ----------------------------------------------------------------------------------------
SEA = (30, 58, 84)
SEA_SHALLOW = (52, 92, 122)
FARM = (156, 172, 98)
WOODS = (62, 104, 58)
MFOREST = (46, 84, 70)
MARSH = (122, 146, 118)
ROCK = (160, 152, 140)
TOWN = (178, 74, 58)
GROUND = (184, 186, 140)         # a land hex no tile dresses (coast and river hexes of farm or marsh)
RIVER = (96, 160, 214)
ROAD = (242, 232, 200)
DEPOT = (246, 196, 48)
TEAM = {1: (52, 118, 222), 2: (214, 58, 48)}
TEAM_NAME = {1: "West", 2: "East"}
INK = (16, 22, 30)               # outlines, text halos
PANEL = (20, 30, 42)             # the legend's and the headers' background
PANEL_TEXT = (226, 232, 238)
PANEL_DIM = (150, 164, 178)
ROLE_RGB = {"wood": (34, 88, 50), "wood_open": (104, 160, 90), "marsh": (86, 150, 152), "farm": (222, 212, 164),
            "town": (132, 86, 156), "open": (238, 236, 228)}   # cover-hiding.png's right half (hex_role)

RIVER_EN = {"Rhein": "Rhine", "Tajo": "Tagus", "Duero": "Douro", "Zapadnaya Dvina": "Daugava"}
FOREST_TILES = set(T.FOREST) | set(T.FOREST_ROADS)


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# --- fonts: the system's (no font of the game's) ----------------------------------------------------------------------
_FONTS = {"regular": ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"),
          "semibold": ("seguisb.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"),
          "bold": ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"),
          "italic": ("segoeuii.ttf", "ariali.ttf", "DejaVuSans-Oblique.ttf", "LiberationSans-Italic.ttf")}
_font_cache: dict = {}


def font(size: int, style: str = "regular") -> ImageFont.FreeTypeFont:
    key = (size, style)
    if key not in _font_cache:
        for name in _FONTS[style]:
            try:
                _font_cache[key] = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        else:
            _font_cache[key] = ImageFont.load_default(size)
    return _font_cache[key]


def shade(rgb: tuple, f: float) -> tuple:
    return tuple(max(0, min(255, int(round(c * f)))) for c in rgb)


# --- the data ---------------------------------------------------------------------------------------------------------
@dataclass
class HQ:
    town: str
    team: int
    x: float
    y: float


@dataclass
class Data:
    plan: HP.Plan
    rivers: list
    land: np.ndarray                 # land (not sea, not lake), north row first, over the whole map
    height: np.ndarray               # the relief, game metres
    elev: np.ndarray                 # the real elevation, metres (the sea floor negative)
    roads: list                      # [(n, 2) map units]
    hqs: list
    depots: list                     # [(x, y)]
    sectors: dict                    # sector -> [polygon [(x, y)]]
    names: dict                      # game key -> English name
    places: list                     # [(kind, text key, x, y)]
    cover: np.ndarray                # the cover picture (cell bits), north row first
    cover_box: tuple                 # (x0, y0, x1, y1) map units
    bridges: list = field(default_factory=list)   # [(x0, y0, x1, y1)]: each crossing's run of water along its road


def load() -> Data:
    folder = C.MOD / "maps" / C.PACK
    plan = pickle.loads((C.BUILD / "v2_plan.pkl").read_bytes())
    rivers = pickle.loads((C.BUILD / "v2_rivers.pkl").read_bytes())
    land = np.load(C.BUILD / "v2_landfrac.npy") >= 0.5
    height = np.load(C.BUILD / "v2_height.npy")
    elev = np.load(C.BUILD / "v2_elev.npy")
    roads = [np.asarray(r["points"], float) for r in _toml(folder / "roads.toml")["road"]]
    scen = _toml(folder / "scenario.toml")
    by_item = {item: (team, name) for team, seats in TEAMS.items() for name, (item, _p) in seats if item is not None}
    by_place = {(team, k): name for team, seats in TEAMS.items() for k, (name, _i) in enumerate(seats, start=1)}
    hqs = [HQ(by_item[m["item"]][1], by_item[m["item"]][0], m["x"], m["y"])
           for m in scen.get("move", []) if m.get("kind") == "StartingPoint" and m["item"] in by_item]
    hqs += [HQ(by_place[(s["team"], s["place"])], s["team"], s["x"], s["y"]) for s in scen.get("start", [])]
    depots = [(s["x"], s["y"]) for s in scen.get("spawn", []) if "Depot" in s.get("what", "")]
    sectors: dict = {}
    for p in scen.get("sectors", {}).get("paint", []):
        if "area" in p and p.get("sector", -1) >= 0:
            sectors.setdefault(p["sector"], []).append([tuple(q) for q in p["area"]])
    with open(C.MOD / "text" / "europa.ville_multi.csv", encoding="utf-8", newline="") as f:
        names = {row["game_key"]: row["us"] for row in csv.DictReader(f)}
    places = [(p["kind"], p.get("text", ""), p["x"], p["y"]) for p in _toml(folder / "places.toml").get("place", [])]
    cover = np.asarray(Image.open(folder / "cover.png").convert("L"))
    box = tuple(_toml(folder / "cover.toml")["picture"]["box"])
    d = Data(plan, rivers, land, height, elev, roads, hqs, depots, sectors, names, places, cover, box)
    d.bridges = water_crossings(d)
    log(f"data: {len(plan.hexes):,} hexes, {len(plan.towns)} towns, {len(roads)} roads, {len(rivers)} river pieces, "
        f"{len(hqs)} HQs, {len(depots)} depots, {len(sectors)} sectors, {len(d.bridges)} bridges")
    return d


def _toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def water_crossings(d: Data, sample: float = 800.0, least: float = 1500.0) -> list:
    """Where the roads cross water, as rusemod.bridges.crossings finds them (each run of water along a road longer than
    `least`, the road sampled every `sample` map units), on the land raster and the rivers' own water (RV.near_mask)."""
    rows, cols = d.land.shape
    water = ~d.land | RV.near_mask(d.rivers, rows, cols)
    out = []
    for ln in d.roads:
        seg = np.hypot(*np.diff(ln, axis=0).T)
        total = float(seg.sum())
        if total <= 0:
            continue
        n = max(1, int(total // sample))
        dist = total * np.arange(n + 1) / n
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        xs, ys = np.interp(dist, cum, ln[:, 0]), np.interp(dist, cum, ln[:, 1])
        wet = water[np.clip((ys / C.MAP_H * rows).astype(int), 0, rows - 1),
                    np.clip((xs / C.MAP_W * cols).astype(int), 0, cols - 1)]
        k = 0
        while k <= n:
            if not wet[k]:
                k += 1
                continue
            s = k
            while k <= n and wet[k]:
                k += 1
            if dist[k - 1] - dist[s] + sample >= least:
                out.append((float(xs[s]), float(ys[s]), float(xs[k - 1]), float(ys[k - 1])))
    return out


# --- a view: a box of the map drawn at some size ------------------------------------------------------------------
@dataclass
class View:
    x0: float
    y0: float
    x1: float
    y1: float
    w: int                           # the final picture's pixels across (its height follows the box)
    ss: int = SS

    @property
    def h(self) -> int:
        return int(round(self.w * (self.y1 - self.y0) / (self.x1 - self.x0)))

    @property
    def k(self) -> float:            # supersampled pixels a map unit
        return self.w * self.ss / (self.x1 - self.x0)

    def px(self, x: float, y: float, final: bool = False) -> tuple[float, float]:
        f = 1.0 / self.ss if final else 1.0
        return ((x - self.x0) * self.k * f, (y - self.y0) * self.k * f)

    def inside(self, x: float, y: float, margin: float = 0.0) -> bool:
        return self.x0 - margin <= x <= self.x1 + margin and self.y0 - margin <= y <= self.y1 + margin


def hex_colour(hx) -> tuple:
    if hx.town is not None:
        return TOWN
    if hx.tile is None:
        if hx.cls == "mforest":
            return MFOREST
        if hx.cls == "rock":
            return ROCK
        if hx.cls == "forest":
            return WOODS       # a wooded coast or river hex: hexdress dresses it with D-Day's small woods
        return GROUND
    if hx.tile in FOREST_TILES:
        return WOODS
    if hx.tile in T.MARSH:
        return MARSH
    return FARM                # the farm tiles and the road tiles over farmland


def land_mask(d: Data, v: View, size: tuple | None = None) -> np.ndarray:
    """Land (bool) at every pixel of `v`'s supersampled canvas (or of `size`): the land raster resampled smoothly."""
    rows, cols = d.land.shape
    W, H = size or (v.w * v.ss, v.h * v.ss)
    im = Image.fromarray(d.land.astype(np.uint8) * 255)
    box = (v.x0 / C.MAP_W * cols, v.y0 / C.MAP_H * rows, v.x1 / C.MAP_W * cols, v.y1 / C.MAP_H * rows)
    return np.asarray(im.resize((W, H), Image.BILINEAR, box=box)) >= 128


def thick_line(dr: ImageDraw.ImageDraw, pts: list, fill, width: float) -> None:
    """A wide polyline with round joints: PIL's own wide line leaves notches between short segments (a river's points
    are a few metres apart), so a disc is put on every point too."""
    w = max(1, int(round(width)))
    dr.line(pts, fill=fill, width=w)
    if w >= 3:
        r = w / 2
        for x, y in pts:
            dr.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def star(cx: float, cy: float, r: float, n: int = 5, inner: float = 0.45) -> list:
    return [(cx + (r if k % 2 == 0 else r * inner) * math.sin(math.pi * k / n),
             cy - (r if k % 2 == 0 else r * inner) * math.cos(math.pi * k / n)) for k in range(2 * n)]


def bridge_deck(dr: ImageDraw.ImageDraw, v: View, b: tuple, least_px: float, width_px: float) -> None:
    """A bridge drawn as a light deck outlined dark along its road's run over the water, at least `least_px` long."""
    (ax, ay), (bx, by) = v.px(b[0], b[1]), v.px(b[2], b[3])
    mx, my = (ax + bx) / 2, (ay + by) / 2
    L = max(math.hypot(bx - ax, by - ay), least_px)
    ang = math.atan2(by - ay, bx - ax) if (bx, by) != (ax, ay) else 0.0
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    hl, hw = L / 2, width_px / 2

    def quad(hl_, hw_):
        return [(mx + sa * ux * hl_ + sb * nx * hw_, my + sa * uy * hl_ + sb * ny * hw_)
                for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    dr.polygon(quad(hl + width_px * 0.35, hw + width_px * 0.35), fill=INK)
    dr.polygon(quad(hl, hw), fill=(250, 246, 236))


def render_map(d: Data, v: View, *, outlines: bool = True, roads: bool = True, rivers: bool = True,
               bridges: str | None = "ring", depots: bool = True, hqs: bool = True, coast_glow: bool = True,
               hex_line: float = 1.0, road_px: float = 1.0, river_px: float = 1.6, marker: float = 1.0) -> Image.Image:
    """The hex plan of the box `v` from above at its final size (RGB). Sizes in final pixels; `marker` scales the
    depot, bridge and HQ symbols. bridges: "ring" (a ring over each crossing), "deck" (a deck along its road) or
    None."""
    W, H = v.w * v.ss, v.h * v.ss
    s = v.ss
    img = Image.new("RGB", (W, H), GROUND)
    dr = ImageDraw.Draw(img)
    rc = T.HEX_RC
    for hx in d.plan.hexes.values():
        if hx.kind == HP.WATER or not v.inside(hx.x, hx.y, 2 * rc):
            continue
        col = hex_colour(hx)
        dr.polygon([v.px(x, y) for x, y in T.corners(hx.x, hx.y)], fill=col,
                   outline=shade(col, 0.80) if outlines else None,
                   width=max(1, int(round(hex_line * s))) if outlines else 0)
    # the sea and the lakes over everything off the land, the shallows a little lighter along the coast
    land = land_mask(d, v)
    sea = np.empty((H, W, 3), np.uint8)
    sea[:] = SEA
    if coast_glow:
        dist = ndimage.distance_transform_edt(~land) / s           # final pixels from the coast
        t = np.exp(-dist / 5.0)[..., None]
        sea = (np.asarray(SEA, float) * (1 - t) + np.asarray(SEA_SHALLOW, float) * t).astype(np.uint8)
    arr = np.asarray(img).copy()
    arr[~land] = sea[~land]
    img = Image.fromarray(arr)
    dr = ImageDraw.Draw(img)
    if rivers:
        for rv in d.rivers:
            if _crosses(v, rv.pts):
                thick_line(dr, [v.px(x, y) for x, y in rv.pts], RIVER, max(river_px * s, rv.width_m * C.M * v.k))
    if roads:
        for ln in d.roads:
            if _crosses(v, ln):
                thick_line(dr, [v.px(x, y) for x, y in ln], ROAD, max(road_px * s, 7 * C.M * v.k))
    if bridges == "deck":
        for b in d.bridges:
            bridge_deck(dr, v, b, 7 * s * marker, 3.2 * s * marker)
    elif bridges == "ring":
        for b in d.bridges:
            x, y = v.px((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            r = 4.2 * s * marker
            dr.ellipse([x - r, y - r, x + r, y + r], fill=(250, 246, 236), outline=INK, width=int(round(1.6 * s)))
    if depots:
        for x, y in d.depots:
            if v.inside(x, y, 20_000):
                px, py = v.px(x, y)
                r = 3.2 * s * marker
                dr.rectangle([px - r, py - r, px + r, py + r], fill=DEPOT, outline=INK, width=int(round(1.0 * s)))
    if hqs:
        for q in d.hqs:
            if v.inside(q.x, q.y, 50_000):
                px, py = v.px(q.x, q.y)
                dr.polygon(star(px, py, 10.5 * s * marker), fill=TEAM[q.team], outline=(255, 255, 255),
                           width=int(round(1.4 * s)))
    return img.resize((v.w, v.h), Image.LANCZOS)


def _crosses(v: View, ln: np.ndarray, margin: float = 20_000.0) -> bool:
    """Whether the polyline's bounding box meets the view's box (`margin` map units round it)."""
    lo, hi = ln.min(axis=0), ln.max(axis=0)
    return not (hi[0] < v.x0 - margin or lo[0] > v.x1 + margin or hi[1] < v.y0 - margin or lo[1] > v.y1 + margin)


# --- labels -----------------------------------------------------------------------------------------------------------
class Labels:
    """Text on a picture, each label put in the first of its places that overlaps none already taken."""

    def __init__(self, img: Image.Image, pad: int = 2):
        self.img, self.dr, self.pad = img, ImageDraw.Draw(img), pad
        self.taken: list = []

    def reserve(self, box: tuple) -> None:
        self.taken.append(box)

    def _free(self, b: tuple) -> bool:
        W, H = self.img.size
        if b[0] < 2 or b[1] < 2 or b[2] > W - 2 or b[3] > H - 2:
            return False
        p = self.pad
        return not any(b[0] - p < t[2] and t[0] < b[2] + p and b[1] - p < t[3] and t[1] < b[3] + p for t in self.taken)

    def text(self, x: float, y: float, text: str, fnt, fill=(255, 255, 255), halo=INK, halo_w: int = 2,
             gap: float = 7.0, where=("r", "l", "a", "b"), force: bool = False) -> bool:
        spots = {"r": ((x + gap, y), "lm"), "l": ((x - gap, y), "rm"), "a": ((x, y - gap), "mb"),
                 "b": ((x, y + gap), "mt"), "c": ((x, y), "mm")}
        W, H = self.img.size
        for i, k in enumerate(where):
            xy, anchor = spots[k]
            b = self.dr.textbbox(xy, text, font=fnt, anchor=anchor, stroke_width=halo_w)
            if force and i == len(where) - 1:      # the last place, kept inside the picture
                dx = max(0, 4 - b[0]) - max(0, b[2] - (W - 4))
                dy = max(0, 4 - b[1]) - max(0, b[3] - (H - 4))
                xy, b = (xy[0] + dx, xy[1] + dy), (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)
            if self._free(b) or (force and i == len(where) - 1):
                self.dr.text(xy, text, font=fnt, anchor=anchor, fill=fill, stroke_width=halo_w, stroke_fill=halo)
                self.taken.append(b)
                return True
        return False

    def pill(self, x: float, y: float, text: str, fnt, bg: tuple, gap: float = 13.0,
             where=("r", "l", "a", "b")) -> bool:
        """White text on a rounded box of colour `bg` (the HQs' names)."""
        tw, th = (lambda b: (b[2] - b[0], b[3] - b[1]))(self.dr.textbbox((0, 0), text, font=fnt, anchor="lt"))
        px, py = 7, 4
        bw, bh = tw + 2 * px, th + 2 * py + 2
        for k in where:
            if k == "r":
                b = (x + gap, y - bh / 2, x + gap + bw, y + bh / 2)
            elif k == "l":
                b = (x - gap - bw, y - bh / 2, x - gap, y + bh / 2)
            elif k == "a":
                b = (x - bw / 2, y - gap - bh, x + bw / 2, y - gap)
            else:
                b = (x - bw / 2, y + gap, x + bw / 2, y + gap + bh)
            if self._free(b) or k == where[-1]:
                b = tuple(int(round(c)) for c in b)
                self.dr.rounded_rectangle((b[0] + 1, b[1] + 2, b[2] + 1, b[3] + 2), radius=bh // 2, fill=INK)
                self.dr.rounded_rectangle(b, radius=bh // 2, fill=bg, outline=(255, 255, 255), width=2)
                self.dr.text(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), text, font=fnt, anchor="mm", fill=(255, 255, 255))
                self.taken.append(b)
                return True
        return False


def reserve_markers(lab: Labels, d: Data, v: View, hq_r: float = 11, depot_r: float = 4, bridge_r: float = 5) -> None:
    for q in d.hqs:
        x, y = v.px(q.x, q.y, final=True)
        lab.reserve((x - hq_r, y - hq_r, x + hq_r, y + hq_r))
    for x, y in d.depots:
        x, y = v.px(x, y, final=True)
        lab.reserve((x - depot_r, y - depot_r, x + depot_r, y + depot_r))
    for b in d.bridges:
        x, y = v.px((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, final=True)
        lab.reserve((x - bridge_r, y - bridge_r, x + bridge_r, y + bridge_r))


def reserve_towns(lab: Labels, d: Data, v: View) -> None:
    """The town hexes kept free of later labels (the rivers' names)."""
    r = T.HEX_R * v.k / v.ss * 0.8
    for keys in d.plan.towns.values():
        for k in keys:
            x, y = v.px(d.plan.hexes[k].x, d.plan.hexes[k].y, final=True)
            lab.reserve((x - r, y - r, x + r, y + r))


def town_spots(d: Data) -> list:
    """[(name, x, y, hexes)]: each town's middle (the mean of its hexes' centres), the biggest first."""
    out = []
    for name, keys in d.plan.towns.items():
        out.append((name, float(np.mean([d.plan.hexes[k].x for k in keys])),
                    float(np.mean([d.plan.hexes[k].y for k in keys])), len(keys)))
    return sorted(out, key=lambda t: (-t[3], t[0]))


def hq_labels(lab: Labels, d: Data, v: View, size: int = 17) -> None:
    for q in sorted(d.hqs, key=lambda q: q.x):
        x, y = v.px(q.x, q.y, final=True)
        if 0 <= x <= v.w and 0 <= y <= v.h:
            lab.pill(x, y, q.town, font(size, "bold"), TEAM[q.team])


def town_labels(lab: Labels, d: Data, v: View, size: int = 14, skip_hq: bool = True) -> None:
    hq_towns = {q.town for q in d.hqs} if skip_hq else set()
    for name, x, y, _n in town_spots(d):
        if name in hq_towns or not v.inside(x, y):
            continue
        px, py = v.px(x, y, final=True)
        lab.text(px, py, name, font(size, "semibold"), gap=0.0, where=("c", "a", "b", "r", "l"))


def river_labels(img: Image.Image, lab: Labels, d: Data, v: View, size: int = 15, offset: float = 11.0) -> None:
    """Each river's name once, along its line, beside its longest stretch in the view."""
    done = set()
    fnt = font(size, "italic")
    pieces = sorted(d.rivers, key=lambda rv: -len(rv.pts))
    for rv in pieces:
        name = RIVER_EN.get(rv.name, rv.name)
        if name in done:
            continue
        p = rv.pts
        inside = np.array([v.inside(x, y, -30_000) for x, y in p])
        if inside.sum() < 60:
            continue
        idx = np.nonzero(inside)[0]
        order = [idx[len(idx) // 2]] + [idx[int(len(idx) * f)] for f in (0.35, 0.65, 0.25, 0.75, 0.15, 0.85)]
        for k in order:
            a, b = p[max(0, k - 25)], p[min(len(p) - 1, k + 25)]
            ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            if ang > 90:
                ang -= 180
            elif ang < -90:
                ang += 180
            if abs(ang) > 60:
                continue
            x, y = v.px(*p[k], final=True)
            nrm = math.radians(ang - 90)
            cx, cy = x + math.cos(nrm) * offset, y + math.sin(nrm) * offset
            tb = ImageDraw.Draw(img).textbbox((0, 0), name, font=fnt, anchor="lt", stroke_width=2)
            tw, th = tb[2] - tb[0] + 6, tb[3] - tb[1] + 6
            tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            ImageDraw.Draw(tile).text((tw / 2, th / 2), name, font=fnt, anchor="mm", fill=(214, 236, 255),
                                      stroke_width=2, stroke_fill=(18, 44, 74))
            rot = tile.rotate(-ang, resample=Image.BICUBIC, expand=True)
            box = (cx - rot.width / 2, cy - rot.height / 2, cx + rot.width / 2, cy + rot.height / 2)
            shrink = (box[0] + rot.width * 0.15, box[1] + rot.height * 0.15, box[2] - rot.width * 0.15,
                      box[3] - rot.height * 0.15)
            if lab._free(shrink):
                img.paste(rot, (int(round(box[0])), int(round(box[1]))), rot)
                lab.reserve(shrink)
                done.add(name)
                break


# --- legends ----------------------------------------------------------------------------------------------------------
def legend(width: int, items: list, note: str = "", size: int = 15, row_h: int = 30, pad: int = 18) -> Image.Image:
    """A strip of `items` [(symbol, colour, label)] in rows across `width` (symbol: hex, line, river, bridge, deck,
    depot, star, square, or "head": the label alone, a row's heading; None: a new row), with an optional `note` on the
    right of its last row."""
    fnt, head = font(size), font(size, "semibold")
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    sym_w, gap = 22, 22
    rows, x = [[]], pad
    for it in items:
        if it is None:                    # a row break
            rows.append([])
            x = pad
            continue
        if it[0] == "head":
            rows[-1].append((x - sym_w - 8, it))
            x += probe.textlength(it[2], font=head) + gap - 4
            continue
        tw = probe.textlength(it[2], font=fnt)
        need = sym_w + 8 + tw + gap
        if x + need > width - pad and rows[-1]:
            rows.append([])
            x = pad
        rows[-1].append((x, it))
        x += need
    note_w = probe.textlength(note, font=font(size - 1)) if note else 0
    if note and x + note_w > width - pad:
        rows.append([])
    H = pad + row_h * len(rows) + pad // 2
    img = Image.new("RGB", (width * SS, H * SS), PANEL)
    dr = ImageDraw.Draw(img)
    for r, row in enumerate(rows):
        cy = (pad + row_h * r + row_h / 2) * SS
        for x, (sym, col, _label) in row:
            cx = (x + sym_w / 2) * SS
            _symbol(dr, sym, col, cx, cy)
    img = img.resize((width, H), Image.LANCZOS)
    dr = ImageDraw.Draw(img)
    for r, row in enumerate(rows):
        cy = pad + row_h * r + row_h / 2
        for x, (sym, _c, label) in row:
            dr.text((x + sym_w + 8, cy), label, font=head if sym == "head" else fnt, anchor="lm",
                    fill=PANEL_DIM if sym == "head" else PANEL_TEXT)
    if note:
        dr.text((width - pad, pad + row_h * (len(rows) - 1) + row_h / 2), note, font=font(size - 1), anchor="rm",
                fill=PANEL_DIM)
    return img


def _symbol(dr: ImageDraw.ImageDraw, sym: str, col, cx: float, cy: float) -> None:
    s = SS
    if sym == "hex":
        a = [math.radians(60 * k + 30) for k in range(6)]
        dr.polygon([(cx + 10 * s * math.cos(t), cy + 10 * s * math.sin(t)) for t in a], fill=col,
                   outline=shade(col, 0.75), width=s)
    elif sym == "square":
        dr.rectangle([cx - 9 * s, cy - 8 * s, cx + 9 * s, cy + 8 * s], fill=col, outline=shade(col, 0.7), width=s)
    elif sym in ("line", "river"):
        dr.line([(cx + dx * s, cy + dy * s) for dx, dy in ((-11, 3), (-3, -3), (4, 2), (11, -3))], fill=col,
                width=int((3 if sym == "river" else 2.4) * s), joint="curve")
    elif sym == "bridge":
        r = 4.6 * s
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 246, 236), outline=INK, width=int(1.6 * s))
    elif sym == "deck":                   # a deck over a short stretch of river
        dr.rectangle([cx - 5 * s, cy - 11 * s, cx + 5 * s, cy + 11 * s], fill=RIVER)
        dr.rectangle([cx - 11 * s, cy - 3.6 * s, cx + 11 * s, cy + 3.6 * s], fill=(250, 246, 236), outline=INK,
                     width=int(1.4 * s))
    elif sym == "depot":
        r = 4.2 * s
        dr.rectangle([cx - r, cy - r, cx + r, cy + r], fill=DEPOT, outline=INK, width=int(1.2 * s))
    elif sym == "star":
        dr.polygon(star(cx, cy, 10.5 * s), fill=col, outline=(255, 255, 255), width=int(1.4 * s))
    # ("head": no symbol)


MAP_ITEMS = [("hex", FARM, "Farmland"), ("hex", WOODS, "Woods"), ("hex", MFOREST, "Mountain forest"),
             ("hex", ROCK, "Rock, high mountains"), ("hex", MARSH, "Marsh"),
             ("hex", GROUND, "Open coast and river land"), ("hex", TOWN, "Town"),
             None, ("line", ROAD, "Road (supply route)"), ("river", RIVER, "Big river (impassable)"),
             ("bridge", None, "Bridge"), ("depot", None, "Supply depot"),
             ("star", TEAM[1], "HQ, team West"), ("star", TEAM[2], "HQ, team East")]


def stack(*parts: Image.Image, bg=PANEL) -> Image.Image:
    W = max(p.width for p in parts)
    out = Image.new("RGB", (W, sum(p.height for p in parts)), bg)
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    return out


def header(width: int, text: str, sub: str = "", size: int = 20, h: int = 44) -> Image.Image:
    img = Image.new("RGB", (width, h), PANEL)
    dr = ImageDraw.Draw(img)
    dr.text((16, h / 2), text, font=font(size, "semibold"), anchor="lm", fill=PANEL_TEXT)
    if sub:
        x = 16 + dr.textlength(text, font=font(size, "semibold")) + 12
        dr.text((x, h / 2 + 1), sub, font=font(size - 5), anchor="lm", fill=PANEL_DIM)
    return img


KEY_COLOURS = [SEA, FARM, WOODS, MFOREST, MARSH, ROCK, TOWN, GROUND, RIVER, ROAD, DEPOT, TEAM[1], TEAM[2], INK, PANEL,
               PANEL_TEXT, PANEL_DIM, (255, 255, 255), (250, 246, 236)] + list(ROLE_RGB.values())


def save(img: Image.Image, path: Path, limit: int = LIMIT) -> None:
    """The picture as a PNG; while it is over `limit` bytes, its colours cut down (no dithering) to a palette that
    keeps the map's own colours (KEY_COLOURS) exact and fits the rest by median cut."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    for colours in (256, 192, 128, 96):
        if path.stat().st_size <= limit:
            break
        rest = img.quantize(colours - len(KEY_COLOURS), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        pal = rest.getpalette()[: 3 * (colours - len(KEY_COLOURS))] + [c for rgb in KEY_COLOURS for c in rgb]
        ref = Image.new("P", (1, 1))
        ref.putpalette(pal + [0] * (768 - len(pal)))
        img.quantize(palette=ref, dither=Image.Dither.NONE).save(path, optimize=True)
    log(f"{path.name}: {img.width} x {img.height}, {path.stat().st_size / 1024:.0f} KB")


# --- the pictures -----------------------------------------------------------------------------------------------------
def overview(d: Data, out: Path) -> None:
    v = View(0.0, 0.0, C.MAP_W, C.MAP_H, 1800)
    img = render_map(d, v, hex_line=0.55, road_px=0.9, river_px=1.4, marker=0.95)
    lab = Labels(img)
    reserve_markers(lab, d, v)
    hq_labels(lab, d, v, size=16)
    W, H = C.MAP_W / C.M / 1000, C.MAP_H / C.M / 1000
    leg = legend(img.width, MAP_ITEMS, note=f"{C.CELLS[0]} x {C.CELLS[1]} cells ({W:.1f} x {H:.1f} km in game) · "
                                            f"one hex {T.HEX_A / C.M:.0f} m across · {len(d.bridges)} bridges · "
                                            f"{len(d.depots)} depots · {len(d.plan.towns)} towns")
    save(stack(img, leg), out / "overview.png")


def detail(d: Data, out: Path) -> None:
    v = View(1_560_000.0, 1_020_000.0, 3_760_000.0, 2_260_000.0, 1800)
    img = render_map(d, v, hex_line=0.8, road_px=1.4, river_px=2.0, bridges="deck", marker=1.6)
    lab = Labels(img)
    reserve_markers(lab, d, v, hq_r=14, depot_r=6, bridge_r=10)
    hq_labels(lab, d, v, size=18)
    town_labels(lab, d, v, size=16)
    reserve_towns(lab, d, v)
    river_labels(img, lab, d, v, size=16)
    leg = legend(img.width, [("deck", None, "Bridge") if it and it[0] == "bridge" else it for it in MAP_ITEMS],
                 note="Western and Central Europe: London, Paris, Berlin, Warsaw, Vienna")
    save(stack(img, leg), out / "detail-central.png")


def hex_role(hx) -> str:
    """What the build makes of a hex, from the hex plan alone (collision.py): "town" (its houses solid, its streets
    open, its buildings block sight), "wood" (one of D-Day's forest tiles: infantry hide, vehicles kept out but on the
    roads, tracks and clearings), "wood_open" (a mountain forest or a coast or river wood no tile covers: infantry
    hide, vehicles pass), "marsh", "farm" (the farm tiles and the road tiles over farmland: units hide in their
    woodlots) or "open" (rock and bare ground: no cover)."""
    if hx.town is not None:
        return "town"
    if hx.tile in CO.WOOD_TILES:
        return "wood"
    if hx.tile is None:
        return "wood_open" if CO.whole_cover(hx) else "open"
    if hx.tile in T.MARSH:
        return "marsh"
    return "farm"


def role_shares(d: Data, step_m: float = 8.0) -> dict:
    """{role: (hexes, share hiding, share blocking)} over the whole map: the cover picture's two bits averaged over
    the ground of each role's hexes (sampled `step_m` game metres apart). Only these numbers are taken from the
    picture; the picture itself is not drawn."""
    px0, py0, px1, py1 = d.cover_box
    rows, cols = d.cover.shape
    g, inside = CO.hex_grid(step_m * C.M)
    gx, gy = np.meshgrid(g, g)
    gx, gy = gx[inside], gy[inside]
    pts: dict = {}
    for hx in d.plan.hexes.values():
        if hx.kind != HP.WATER:
            pts.setdefault(hex_role(hx), []).append((hx.x, hx.y))
    out = {}
    for role, mids in pts.items():
        m = np.asarray(mids, float)
        X = (m[:, 0:1] + gx[None, :]).ravel()
        Y = (m[:, 1:2] + gy[None, :]).ravel()
        v = d.cover[np.clip(((Y - py0) / (py1 - py0) * rows).astype(np.int64), 0, rows - 1),
                    np.clip(((X - px0) / (px1 - px0) * cols).astype(np.int64), 0, cols - 1)]
        out[role] = (len(mids), float(((v & CO.FOREST_BIT) != 0).mean()), float(((v & CO.BLOCKED_BIT) != 0).mean()))
    return out


def render_roles(d: Data, v: View) -> Image.Image:
    """The hexes of the box `v` coloured by hex_role, with the water, the roads (open through the woods) and the
    bridges over them, at its final size (RGB). Drawn from the hex plan, the land and the roads alone."""
    W, H = v.w * v.ss, v.h * v.ss
    s = v.ss
    img = Image.new("RGB", (W, H), ROLE_RGB["open"])
    dr = ImageDraw.Draw(img)
    for hx in d.plan.hexes.values():
        if hx.kind == HP.WATER or not v.inside(hx.x, hx.y, 2 * T.HEX_RC):
            continue
        col = ROLE_RGB[hex_role(hx)]
        dr.polygon([v.px(x, y) for x, y in T.corners(hx.x, hx.y)], fill=col, outline=shade(col, 0.82), width=s)
    land = land_mask(d, v)
    arr = np.asarray(img).copy()
    arr[~land] = SEA
    img = Image.fromarray(arr)
    dr = ImageDraw.Draw(img)
    for rv in d.rivers:
        if _crosses(v, rv.pts):
            thick_line(dr, [v.px(x, y) for x, y in rv.pts], RIVER, max(2.0 * s, rv.width_m * C.M * v.k))
    for ln in d.roads:
        if _crosses(v, ln):
            w = max(1.6 * s, 7 * C.M * v.k)
            thick_line(dr, [v.px(x, y) for x, y in ln], INK, w + 1.6 * s)
            thick_line(dr, [v.px(x, y) for x, y in ln], ROAD, w)
    for b in d.bridges:
        bridge_deck(dr, v, b, 7 * s * 1.6, 3.2 * s * 1.6)
    return img.resize((v.w, v.h), Image.LANCZOS)


def cover_figure(d: Data, out: Path, cx: float = 3_040_000.0, cy: float = 1_780_000.0, cols: int = 300, rows: int = 200,
                 scale: int = 3) -> None:
    """The hex plan and what the build makes of each hex (hex_role: where units hide, what is closed to vehicles,
    where buildings block sight) of the same corner side by side (by default Prague: a town, woods, farms and a
    river), a box of `cols` x `rows` cells of the cover grid around (cx, cy), each cell `scale` pixels square. Both
    halves are drawn from the hex plan; the legend gives each kind of hex's shares of hiding and blocking ground
    (role_shares)."""
    px0, py0, px1, py1 = d.cover_box
    crow, ccol = d.cover.shape
    cw, ch = (px1 - px0) / ccol, (py1 - py0) / crow          # map units a cover cell is across
    c0 = int(round((cx - px0) / cw - cols / 2))
    r0 = int(round((cy - py0) / ch - rows / 2))
    x0, y0 = px0 + c0 * cw, py0 + r0 * ch
    v = View(x0, y0, x0 + cols * cw, y0 + rows * ch, cols * scale)
    left = render_map(d, v, hex_line=0.9, road_px=1.6, river_px=2.0, bridges="deck", marker=1.6)
    lab = Labels(left)
    reserve_markers(lab, d, v, hq_r=14, depot_r=6, bridge_r=10)
    hq_labels(lab, d, v, size=17)
    town_labels(lab, d, v, size=17)
    reserve_towns(lab, d, v)
    river_labels(left, lab, d, v, size=17)
    right = render_roles(d, v)
    rl = Labels(right)
    for name, x, y, _n in town_spots(d):
        if v.inside(x, y):
            px, py = v.px(x, y, final=True)
            rl.text(px, py, name, font(17, "semibold"), gap=0.0, where=("c", "a", "b"))
    gap = 12
    W = left.width + gap + right.width
    body = Image.new("RGB", (W, left.height), PANEL)
    body.paste(left, (0, 0))
    body.paste(right, (left.width + gap, 0))
    heads = Image.new("RGB", (W, 46), PANEL)
    heads.paste(header(left.width, "Hex plan", "D-Day's own tiles placed by reference"), (0, 0))
    heads.paste(header(right.width, "Hiding and movement", "what the build makes of each kind of hex"),
                (left.width + gap, 0))
    sh = role_shares(d)
    whole = View(px0, py0, px1, py1, ccol, ss=1)
    on_land = land_mask(d, whole, size=(ccol, crow))
    hides = ((d.cover & CO.FOREST_BIT) != 0)[on_land].mean()
    blocks = ((d.cover & CO.BLOCKED_BIT) != 0)[on_land].mean()
    log("hiding / blocking by kind of hex: " + ", ".join(f"{r} {n} hexes {f:.0%} / {b:.1%}"
                                                         for r, (n, f, b) in sorted(sh.items())))
    shown = {hex_colour(hx) for hx in d.plan.hexes.values() if hx.kind != HP.WATER and v.inside(hx.x, hx.y, T.HEX_R)}
    plan_items = [it for it in MAP_ITEMS if it and it[0] == "hex" and it[1] in shown]
    plan_items += [("line", ROAD, "Road"), ("river", RIVER, "River")]
    if any(v.inside((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in d.bridges):
        plan_items.append(("deck", None, "Bridge"))
    if any(v.inside(x, y) for x, y in d.depots):
        plan_items.append(("depot", None, "Supply depot"))

    def pc(role: str, which: int) -> str:
        return f"{sh[role][which]:.0%}" if role in sh else "-"
    role_items = [("hex", ROLE_RGB["wood"], f"Woods: infantry hide ({pc('wood', 1)}), vehicles only on roads and "
                                            f"tracks"),
                  ("hex", ROLE_RGB["wood_open"], f"Mountain, coast and river woods: hide ({pc('wood_open', 1)}), "
                                                 f"open to vehicles"),
                  ("hex", ROLE_RGB["marsh"], f"Marsh: hides ({pc('marsh', 1)})"),
                  ("hex", ROLE_RGB["farm"], f"Farmland: hides in woodlots ({pc('farm', 1)})"),
                  ("hex", ROLE_RGB["town"], f"Town: solid houses, open streets; buildings block sight "
                                            f"({pc('town', 2)})"),
                  ("hex", ROLE_RGB["open"], "Open ground (coast and river land, rock): no cover")]
    seen = {ROLE_RGB[hex_role(hx)] for hx in d.plan.hexes.values()
            if hx.kind != HP.WATER and v.inside(hx.x, hx.y, T.HEX_R)}
    role_items = [it for it in role_items if it[1] in seen]
    leg = legend(W, [("head", None, "Hex plan:")] + plan_items + [None, ("head", None, "Hiding and movement:")]
                 + role_items,
                 note=f"(n%): share of that kind of hex's ground, whole map · all land: {hides:.0%} hides, "
                      f"{blocks:.1%} blocks · built, not yet played")
    save(stack(heads, body, leg), out / "cover-hiding.png")


def relief_sectors(d: Data, out: Path, w: int = 1800) -> None:
    """The relief hill-shaded and tinted by height, the sea by depth, with the sectors (their borders faint over the
    sea) and the names the map shows over them."""
    h = d.height.astype(np.float64)
    H = int(round(w * C.MAP_H / C.MAP_W))

    def small(a: np.ndarray) -> np.ndarray:      # the whole raster averaged down to the picture's pixels
        return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((w, H), Image.BOX), np.float64)
    hs = small(h)
    land = small(d.land.astype(np.float32)) >= 0.5
    elev = small(d.elev)
    k = (C.MAP_W / C.M) / w                                   # game metres a pixel
    gy, gx = np.gradient(hs * 4.0, k)                         # (4 x the height: the shapes read at this size)
    az, alt = math.radians(315), math.radians(42)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    shadev = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    shadev = np.clip(shadev, 0, 1)
    stops = [(0, (112, 150, 92)), (8, (146, 170, 104)), (30, (188, 182, 122)), (70, (170, 140, 98)),
             (120, (142, 116, 96)), (160, (206, 200, 192)), (200, (248, 248, 250))]
    zs = np.array([z for z, _c in stops], float)
    tint = np.stack([np.interp(hs, zs, [c[i] for _z, c in stops]) for i in range(3)], -1)
    lit = tint * (0.55 + 0.65 * shadev[..., None]) - 18
    depth = np.clip(-elev / 3000.0, 0, 1)[..., None]
    sea = np.asarray(SEA_SHALLOW, float) * (1 - depth) + np.asarray((20, 40, 62), float) * depth
    rgb = np.where(land[..., None], lit, sea)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    v = View(0.0, 0.0, C.MAP_W, C.MAP_H, w, ss=SS)
    borders = Image.new("RGBA", (w * SS, H * SS), (0, 0, 0, 0))
    bd = ImageDraw.Draw(borders)
    for polys in d.sectors.values():
        for poly in polys:
            pts = [v.px(x, y) for x, y in poly]
            bd.line(pts + pts[:1], fill=(255, 255, 255, 210), width=int(1.6 * SS), joint="curve")
    borders = borders.resize((w, H), Image.LANCZOS)
    alpha = np.asarray(borders.getchannel("A"), float) * np.where(ndimage.binary_dilation(land, iterations=2), 1.0, 0.4)
    borders.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    over = Image.new("RGBA", (w * SS, H * SS), (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    for rv in d.rivers:
        thick_line(od, [v.px(x, y) for x, y in rv.pts], RIVER + (255,), 1.6 * SS)
    for q in d.hqs:
        px, py = v.px(q.x, q.y)
        od.polygon(star(px, py, 9 * SS), fill=TEAM[q.team] + (255,), outline=(255, 255, 255, 255), width=int(1.3 * SS))
    over = over.resize((w, H), Image.LANCZOS)
    img = Image.alpha_composite(Image.alpha_composite(img.convert("RGBA"), borders), over).convert("RGB")
    lab = Labels(img)
    reserve_markers(lab, d, v, hq_r=10, depot_r=0, bridge_r=0)
    for kind, key, x, y in d.places:
        if kind == "LabelMontagne" and key.startswith("EUS"):
            px, py = v.px(x, y, final=True)
            name = d.names.get(key, key).upper()
            lab.text(px, py, " ".join(name.split()), font(15, "bold"), fill=(255, 255, 255), halo=(30, 34, 40),
                     halo_w=3, gap=0.0, where=("c", "a", "b"), force=True)
    leg = legend(w, [("line", (255, 255, 255), "Sector border"), ("river", RIVER, "Big river"),
                     ("star", TEAM[1], "HQ, team West"), ("star", TEAM[2], "HQ, team East")],
                 note="Relief from open elevation data, scaled to the game (hill-shaded) · sectors: countries and "
                      "regions of the small ones")
    save(stack(img, leg), out / "relief-sectors.png")


def banner(d: Data, out: Path, w: int = 1280, h: int = 400, x0: float = 100_000.0, y0: float = 1_150_000.0,
           width: float = 3_600_000.0, text_w: int = 560) -> None:
    """The title over the Atlantic on the left (a dark veil under it), the map from Ireland to Warsaw behind."""
    v = View(x0, y0, x0 + width, y0 + width * h / w, w)
    img = render_map(d, v, hex_line=0.6, road_px=1.1, river_px=1.6, marker=1.0, depots=False, hqs=False)
    ramp = np.clip(1.0 - (np.arange(w) - text_w + 60) / 330.0, 0, 1) ** 1.5 * 0.88
    veil = ramp[None, :, None]
    arr = np.asarray(img, float) * (1 - veil) + np.asarray(PANEL, float) * veil
    img = Image.fromarray(arr.astype(np.uint8))
    # the HQs over the veil, and each team's star by its line of capitals (drawn large and scaled down)
    marks = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    md = ImageDraw.Draw(marks)
    for q in d.hqs:
        if v.inside(q.x, q.y):
            md.polygon(star(*v.px(q.x, q.y), 10.5 * SS), fill=TEAM[q.team] + (255,), outline=(255, 255, 255, 255),
                       width=int(1.4 * SS))
    for row, team in enumerate((1, 2)):
        md.polygon(star(70 * SS, (302 + 34 * row) * SS, 9.5 * SS), fill=TEAM[team] + (255,),
                   outline=(255, 255, 255, 255), width=int(1.4 * SS))
    img = Image.alpha_composite(img.convert("RGBA"), marks.resize((w, h), Image.LANCZOS)).convert("RGB")
    lab = Labels(img)
    lab.reserve((0, 0, text_w, h))
    reserve_markers(lab, d, v, depot_r=0, bridge_r=0)
    hq_labels(lab, d, v, size=15)
    dr = ImageDraw.Draw(img)
    dr.text((54, 148), "Ode to Joy", font=font(86, "bold"), anchor="ls", fill=(255, 255, 255))
    dr.text((58, 202), "Europe for R.U.S.E.", font=font(36, "semibold"), anchor="ls", fill=(226, 232, 238))
    dr.text((60, 246), f"An {C.PLAYERS}-player (4 v 4) battle map, generated from open geodata", font=font(19),
            anchor="ls", fill=PANEL_DIM)
    for row, (team, seats) in enumerate(TEAMS.items()):
        towns = ", ".join(name for name, _i in seats)
        dr.text((88, 302 + 34 * row), f"{TEAM_NAME[team]}: {towns}", font=font(18, "semibold"), anchor="lm",
                fill=(236, 240, 244))
    save(img, out / "banner.png")


PICTURES = {"overview": overview, "detail": detail, "cover": cover_figure, "relief": relief_sectors, "banner": banner}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT), help="the folder the pictures go to (default: docs/images)")
    ap.add_argument("--only", help="a comma-separated list of: " + ", ".join(PICTURES))
    args = ap.parse_args()
    out = Path(args.out)
    which = args.only.split(",") if args.only else list(PICTURES)
    unknown = [w for w in which if w not in PICTURES]
    if unknown:
        ap.error(f"unknown picture(s): {', '.join(unknown)}")
    d = load()
    for name in which:
        PICTURES[name](d, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
