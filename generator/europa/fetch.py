"""Downloads the open data the map is made from into data/raw (each source once; files already there are kept).

- Natural Earth 1:10m vectors (public domain), GeoJSON from github.com/nvkelso/natural-earth-vector at its release
  v5.1.2 (the files the map was made from: the same as its master branch, whose geojson/ last changed with v5.1.2);
- AWS Terrain Tiles, Terrarium encoding (open data: SRTM, GMTED, ETOPO1 and others), one zoom over the frame.

The land cover (ESA WorldCover) is landcover.fetch_all; generator/fetch_data.py runs both.
"""
from __future__ import annotations

import math
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config as C

UA = {"User-Agent": "ruse-europa-mapgen/0.1"}
NE_VERSION = "v5.1.2"
NE_BASE = f"https://raw.githubusercontent.com/nvkelso/natural-earth-vector/{NE_VERSION}/geojson"
NE_LAYERS = ("ne_10m_admin_0_countries_deu", "ne_10m_admin_0_countries", "ne_10m_populated_places",
             "ne_10m_rivers_lake_centerlines", "ne_10m_rivers_europe", "ne_10m_lakes", "ne_10m_lakes_europe",
             "ne_10m_roads", "ne_10m_land", "ne_10m_coastline", "ne_10m_minor_islands",
             "ne_10m_geography_regions_polys", "ne_10m_geography_regions_points", "ne_10m_glaciated_areas")
TERRARIUM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
ZOOM = 7


def _get(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def tile_x(lon: float, z: int) -> int:
    return int((lon + 180.0) / 360.0 * 2 ** z)


def tile_y(lat: float, z: int) -> int:
    r = math.radians(lat)
    return int((1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0 * 2 ** z)


def terrarium_tiles(z: int = ZOOM, bbox=C.BBOX) -> list[tuple[int, int, int]]:
    w, s, e, n = bbox
    return [(z, x, y) for x in range(tile_x(w, z), tile_x(e, z) + 1) for y in range(tile_y(n, z), tile_y(s, z) + 1)]


def terrarium_path(z: int, x: int, y: int) -> Path:
    return C.RAW / "terrarium" / str(z) / str(x) / f"{y}.png"


def fetch_all(workers: int = 16) -> None:
    jobs = [(f"{NE_BASE}/{n}.geojson", C.RAW / "ne" / f"{n}.geojson") for n in NE_LAYERS]
    jobs += [(TERRARIUM.format(z=z, x=x, y=y), terrarium_path(z, x, y)) for z, x, y in terrarium_tiles()]
    done = failed = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_get, u, d): u for u, d in jobs}
        for f in futs:
            try:
                done += bool(f.result())
            except Exception as exc:   # (a tile missing at sea is not fatal; said)
                failed += 1
                print("failed:", futs[f], exc, file=sys.stderr)
    print(f"{len(jobs)} files: {done} downloaded, {len(jobs) - done - failed} already there, {failed} failed")


if __name__ == "__main__":
    fetch_all()
