"""Real elevation (metres, sea floor negative) over the frame, from the Terrarium tiles (fetch.py), resampled onto a
grid of the frame (geo.Grid: row 0 at the north edge) through the inverse projection, bilinear."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage

from . import config as C
from . import fetch
from . import geo
from . import project as P

TILE = 256


def mosaic(z: int = fetch.ZOOM):
    """The tiles over the download box as one array of metres, and its first tile's (x, y)."""
    tiles = fetch.terrarium_tiles(z)
    xs = sorted({t[1] for t in tiles})
    ys = sorted({t[2] for t in tiles})
    out = np.zeros((len(ys) * TILE, len(xs) * TILE), np.float32)
    for _z, x, y in tiles:
        path = fetch.terrarium_path(z, x, y)
        a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        h = a[:, :, 0] * 256.0 + a[:, :, 1] + a[:, :, 2] / 256.0 - 32768.0
        r0, c0 = (y - ys[0]) * TILE, (x - xs[0]) * TILE
        out[r0:r0 + TILE, c0:c0 + TILE] = h
    return out, xs[0], ys[0]


def _sample(m: np.ndarray, tx0: int, ty0: int, mx: np.ndarray, my: np.ndarray, z: int) -> np.ndarray:
    """The mosaic's metres at map-unit points (bilinear), shaped like `mx`."""
    lon, lat = P.map_to_lonlat(mx, my)
    n = TILE * 2 ** z
    px = (lon + 180.0) / 360.0 * n - tx0 * TILE - 0.5
    lr = np.radians(lat)
    py = (1.0 - np.log(np.tan(lr) + 1.0 / np.cos(lr)) / math.pi) / 2.0 * n - ty0 * TILE - 0.5
    return ndimage.map_coordinates(m, [py.ravel(), px.ravel()], order=1, mode="nearest").reshape(np.shape(mx))


def on_grid(grid: geo.Grid, z: int = fetch.ZOOM) -> np.ndarray:
    """Metres at every pixel centre of `grid` (float32, rows x cols)."""
    m, tx0, ty0 = mosaic(z)
    mx, my = grid.centres()
    return _sample(m, tx0, ty0, mx, my, z)


def averaged(grid: geo.Grid, k: int = 3, z: int = fetch.ZOOM, band: int = 128) -> np.ndarray:
    """Metres averaged over every pixel of `grid` (float32, rows x cols): k x k points spread evenly over the pixel,
    each bilinear, then their mean. One point a pixel aliased the data (the zoom-7 tiles hold ~1.2 of their pixels a
    relief sample): stripes every ~6 samples across the Alps, the relief probe of 2026-11-07. In bands of `band`
    rows, since the whole fine grid's coordinates would take several GB."""
    m, tx0, ty0 = mosaic(z)
    cw, ch = grid.cell
    xs = (np.arange(grid.cols * k) + 0.5) * cw / k
    out = np.empty((grid.rows, grid.cols), np.float32)
    for r0 in range(0, grid.rows, band):
        r1 = min(grid.rows, r0 + band)
        ys = (r0 * k + np.arange((r1 - r0) * k) + 0.5) * ch / k
        mx, my = np.meshgrid(xs, ys)
        v = _sample(m, tx0, ty0, mx, my, z)
        out[r0:r1] = v.reshape(r1 - r0, k, grid.cols, k).mean(axis=(1, 3))
    return out
