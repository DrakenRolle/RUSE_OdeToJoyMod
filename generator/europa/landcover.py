"""Land cover over the frame from ESA WorldCover 2021 v200 (CC BY 4.0), read without GDAL: each 3° x 3° tile is a
cloud-optimised GeoTIFF whose IFDs all sit in its first ~30 KB; we read only its coarsest overview (562 x 562 pixels,
~600 m, one deflate tile) by HTTP range requests and keep it in data/raw/worldcover/<tile>.png (classes as bytes).

Classes: 10 tree, 20 shrub, 30 grass, 40 crop, 50 built, 60 bare, 70 snow/ice, 80 water, 90 herbaceous wetland,
95 mangrove, 100 moss/lichen, 0 no data.
"""
from __future__ import annotations

import json
import struct
import sys
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

from . import config as C
from . import geo
from . import project as P

BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021"
GRID_URL = f"{BASE}/esa_worldcover_grid.geojson"
TILE_URL = BASE + "/map/ESA_WorldCover_10m_2021_v200_{name}_Map.tif"
DIR = C.RAW / "worldcover"
LEVEL = 6                 # the IFD read: 0 is 36000 px, 6 is 562 px a tile
HEAD = 65536              # bytes read for the IFDs
UA = {"User-Agent": "ruse-europa-mapgen/0.1"}
TREE, SHRUB, GRASS, CROP, BUILT, BARE, SNOW, WATER, WETLAND, MANGROVE, MOSS = 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100

_T = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8}
_F = {1: "B", 3: "H", 4: "I", 16: "Q", 11: "f", 12: "d"}


def _range(url: str, start: int, length: int, tries: int = 5) -> bytes:
    import time
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{start + length - 1}"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def _ifds(buf: bytes) -> list[dict]:
    """A classic little-endian TIFF's IFDs (the tags we need) from its first bytes."""
    assert buf[:4] == b"II*\x00", "not a little-endian classic TIFF"
    off = struct.unpack_from("<I", buf, 4)[0]
    out = []
    while off and off + 2 <= len(buf):
        n = struct.unpack_from("<H", buf, off)[0]
        d = {}
        for k in range(n):
            tag, typ, cnt = struct.unpack_from("<HHI", buf, off + 2 + 12 * k)
            size = _T.get(typ, 1) * cnt
            vo = off + 2 + 12 * k + 8 if size <= 4 else struct.unpack_from("<I", buf, off + 2 + 12 * k + 8)[0]
            if typ in _F and vo + size <= len(buf):
                v = struct.unpack_from("<" + _F[typ] * cnt, buf, vo)
                d[tag] = v if cnt > 1 else v[0]
        out.append(d)
        off = struct.unpack_from("<I", buf, off + 2 + 12 * n)[0]
    return out


def tiles_needed() -> list[tuple[str, float, float]]:
    """(name, west lon, north lat) of the WorldCover tiles over the download box."""
    path = DIR / "esa_worldcover_grid.geojson"
    if not path.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(GRID_URL, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    w, s, e, n = C.BBOX
    out = []
    for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
        name = f["properties"].get("ll_tile") or f["properties"].get("tile")
        ring = np.asarray(f["geometry"]["coordinates"][0])
        lo0, la0, lo1, la1 = ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max()
        if lo1 <= w or lo0 >= e or la1 <= s or la0 >= n:
            continue
        out.append((name, float(lo0), float(la1)))
    return out


def fetch_tile(name: str) -> bool:
    dest = DIR / f"{name}.png"
    if dest.exists():
        return False
    url = TILE_URL.format(name=name)
    head = _range(url, 0, HEAD)
    ifd = _ifds(head)[LEVEL]
    W, H, tw, th = ifd[256], ifd[257], ifd[322], ifd[323]
    offs, cnts = ifd[324], ifd[325]
    if isinstance(offs, int):
        offs, cnts = (offs,), (cnts,)
    nx = -(-W // tw)
    out = np.zeros((-(-H // th) * th, nx * tw), np.uint8)
    lo, hi = min(offs), max(o + c for o, c in zip(offs, cnts))
    blob = _range(url, lo, hi - lo)
    for i, (o, c) in enumerate(zip(offs, cnts)):
        a = np.frombuffer(zlib.decompress(blob[o - lo:o - lo + c]), np.uint8).reshape(th, tw)
        r, cc = divmod(i, nx)
        out[r * th:(r + 1) * th, cc * tw:(cc + 1) * tw] = a
    Image.fromarray(out[:H, :W]).save(dest)
    return True


def fetch_all(workers: int = 4) -> None:
    tiles = tiles_needed()
    got = failed = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_tile, t[0]): t[0] for t in tiles}
        for f in futs:
            try:
                got += bool(f.result())
            except Exception as exc:   # (tiles over open sea don't exist: said, not fatal)
                failed += 1
                print("worldcover tile failed:", futs[f], exc, file=sys.stderr)
    print(f"WorldCover: {len(tiles)} tiles, {got} downloaded, {failed} failed")


def on_grid(grid: geo.Grid) -> np.ndarray:
    """The class at every pixel centre of `grid` (uint8; 0 where no tile: the sea), nearest of the overview."""
    tiles = {t[0]: t for t in tiles_needed()}
    mx, my = grid.centres()
    lon, lat = P.map_to_lonlat(mx, my)
    out = np.zeros((grid.rows, grid.cols), np.uint8)
    for name, (_n, w, n) in tiles.items():
        path = DIR / f"{name}.png"
        if not path.exists():
            continue
        a = np.asarray(Image.open(path))
        sel = (lon >= w) & (lon < w + 3.0) & (lat <= n) & (lat > n - 3.0)
        if not sel.any():
            continue
        c = np.clip(((lon[sel] - w) / 3.0 * a.shape[1]).astype(int), 0, a.shape[1] - 1)
        r = np.clip(((n - lat[sel]) / 3.0 * a.shape[0]).astype(int), 0, a.shape[0] - 1)
        out[sel] = a[r, c]
    return out


def majority(classes: np.ndarray, size: int) -> np.ndarray:
    """Each pixel's most common class over a size x size window (smooths salt-and-pepper)."""
    vals = np.unique(classes)
    best = np.zeros(classes.shape, np.float32) - 1
    out = classes.copy()
    for v in vals:
        f = ndimage.uniform_filter((classes == v).astype(np.float32), size)
        better = f > best
        out[better] = v
        best[better] = f[better]
    return out


if __name__ == "__main__":
    fetch_all()
