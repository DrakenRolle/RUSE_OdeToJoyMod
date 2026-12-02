"""Reading Natural Earth GeoJSON, projecting it into the frame, and drawing it on rasters of the frame.

A raster of the frame ("grid") is `cols` x `rows` pixels over the map's rectangle, row 0 at the north edge (map y
grows south, as an image's rows do). Pixel (c, r)'s centre is at map units ((c + 0.5) * MAP_W / cols,
(r + 0.5) * MAP_H / rows).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import config as C
from . import project as P

NE = C.RAW / "ne"


def load(name: str) -> list[dict]:
    """The features of data/raw/ne/<name>.geojson."""
    with open(NE / f"{name}.geojson", encoding="utf-8") as f:
        return json.load(f)["features"]


def in_bbox(lon, lat, bbox=C.BBOX) -> bool:
    w, s, e, n = bbox
    return w <= lon <= e and s <= lat <= n


def _rings(geom: dict) -> list[list[np.ndarray]]:
    """A (Multi)Polygon's polygons, each a list of rings (outer first), each an (n, 2) lon/lat array."""
    t = geom["type"]
    if t == "Polygon":
        return [[np.asarray(r, dtype=float)[:, :2] for r in geom["coordinates"]]]
    if t == "MultiPolygon":
        return [[np.asarray(r, dtype=float)[:, :2] for r in poly] for poly in geom["coordinates"]]
    return []


def _lines(geom: dict) -> list[np.ndarray]:
    t = geom["type"]
    if t == "LineString":
        return [np.asarray(geom["coordinates"], dtype=float)[:, :2]]
    if t == "MultiLineString":
        return [np.asarray(l, dtype=float)[:, :2] for l in geom["coordinates"]]
    return []


def touches_frame(lonlat: np.ndarray, bbox=C.BBOX) -> bool:
    w, s, e, n = bbox
    return bool(((lonlat[:, 0] >= w) & (lonlat[:, 0] <= e) & (lonlat[:, 1] >= s) & (lonlat[:, 1] <= n)).any())


def polygons(feature: dict) -> list[list[np.ndarray]]:
    """A feature's polygons that touch the download box, projected to map units (rings of (n, 2) arrays)."""
    out = []
    for poly in _rings(feature["geometry"] or {"type": None}):
        if not touches_frame(poly[0]):
            continue
        out.append([np.stack(P.lonlat_to_map(r[:, 0], r[:, 1]), axis=1) for r in poly])
    return out


def lines(feature: dict) -> list[np.ndarray]:
    """A feature's lines that touch the download box, projected to map units."""
    out = []
    for ln in _lines(feature["geometry"] or {"type": None}):
        if len(ln) >= 2 and touches_frame(ln):
            out.append(np.stack(P.lonlat_to_map(ln[:, 0], ln[:, 1]), axis=1))
    return out


@dataclass(frozen=True)
class Grid:
    cols: int
    rows: int

    @property
    def cell(self) -> tuple[float, float]:
        """Map units a pixel is across, down."""
        return C.MAP_W / self.cols, C.MAP_H / self.rows

    def to_px(self, pts: np.ndarray) -> np.ndarray:
        cw, ch = self.cell
        return np.stack([pts[:, 0] / cw, pts[:, 1] / ch], axis=1)

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Map-unit x, y of every pixel centre (rows x cols arrays)."""
        cw, ch = self.cell
        xs = (np.arange(self.cols) + 0.5) * cw
        ys = (np.arange(self.rows) + 0.5) * ch
        return np.meshgrid(xs, ys)


def fill_polygons(grid: Grid, polys: list[list[np.ndarray]], value: int = 1, img: Image.Image | None = None,
                  mode: str = "L") -> Image.Image:
    """Draw polygons (map units) on a grid-sized image: each outer ring filled with `value`, its holes back to 0."""
    if img is None:
        img = Image.new(mode, (grid.cols, grid.rows), 0)
    d = ImageDraw.Draw(img)
    for poly in polys:
        outer = grid.to_px(poly[0])
        if len(outer) >= 3:
            d.polygon([tuple(p) for p in outer], fill=value)
        for hole in poly[1:]:
            h = grid.to_px(hole)
            if len(h) >= 3:
                d.polygon([tuple(p) for p in h], fill=0)
    return img


def draw_lines(grid: Grid, lns: list[np.ndarray], value: int = 1, width: int = 1, img: Image.Image | None = None,
               mode: str = "L") -> Image.Image:
    if img is None:
        img = Image.new(mode, (grid.cols, grid.rows), 0)
    d = ImageDraw.Draw(img)
    for ln in lns:
        px = grid.to_px(ln)
        if len(px) >= 2:
            d.line([tuple(p) for p in px], fill=value, width=width)
    return img


def as_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img)


def simplify(line: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on an (n, 2) polyline, `tol` in its own units; the ends kept."""
    if len(line) <= 2:
        return line
    keep = np.zeros(len(line), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(line) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = line[a], line[b]
        seg = q - p
        n = np.hypot(*seg)
        pts = line[a + 1:b]
        if n == 0:
            d = np.hypot(*(pts - p).T)
        else:
            d = np.abs(seg[0] * (pts[:, 1] - p[1]) - seg[1] * (pts[:, 0] - p[0])) / n
        i = int(np.argmax(d))
        if d[i] > tol:
            k = a + 1 + i
            keep[k] = True
            stack.append((a, k))
            stack.append((k, b))
    return line[keep]


def clip_to_map(line: np.ndarray, margin: float = 0.0) -> list[np.ndarray]:
    """The runs of a polyline (map units) inside the map's rectangle (points outside dropped, runs split there)."""
    inside = ((line[:, 0] >= -margin) & (line[:, 0] <= C.MAP_W + margin)
              & (line[:, 1] >= -margin) & (line[:, 1] <= C.MAP_H + margin))
    runs, cur = [], []
    for p, ok in zip(line, inside):
        if ok:
            cur.append(p)
        elif cur:
            if len(cur) >= 2:
                runs.append(np.asarray(cur))
            cur = []
    if len(cur) >= 2:
        runs.append(np.asarray(cur))
    return runs


def save_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
