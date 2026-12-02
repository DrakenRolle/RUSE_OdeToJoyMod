"""A quick look at the frame: land, sectors, lakes, rivers, roads and the even towns, 1 px = 1 km (build/preview.png)."""
from __future__ import annotations

import colorsys
import sys

import numpy as np
from PIL import Image, ImageDraw

from europa import cities, config as C, geo
from europa.sectors_plan import SECTORS, SECTOR_OF

PX_KM = 1.0


def main() -> int:
    grid = geo.Grid(int((C.X1 - C.X0) / PX_KM), int((C.Y1 - C.Y0) / PX_KM))
    land_polys = [p for f in geo.load("ne_10m_land") for p in geo.polygons(f)]
    land = geo.as_array(geo.fill_polygons(grid, land_polys)) > 0
    sec = Image.new("L", (grid.cols, grid.rows), 255)
    missing = set()
    for f in geo.load(C.COUNTRIES):
        a3 = f["properties"]["ADM0_A3"]
        polys = geo.polygons(f)
        if not polys:
            continue
        sid = SECTOR_OF.get(a3)
        if sid is None:
            missing.add((a3, f["properties"]["NAME"]))
            continue
        idx = [s[0] for s in SECTORS].index(sid)
        geo.fill_polygons(grid, polys, idx, img=sec)
    sec = np.asarray(sec)
    rgb = np.zeros((grid.rows, grid.cols, 3), np.uint8)
    rgb[:] = (40, 70, 120)
    pal = []
    for i in range(len(SECTORS)):
        h = (i * 0.618034) % 1.0
        pal.append(tuple(int(255 * v) for v in colorsys.hsv_to_rgb(h, 0.35, 0.85)))
    for i, c in enumerate(pal):
        rgb[(sec == i) & land] = c
    rgb[land & (sec == 255)] = (160, 160, 160)
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    lakes = [p for name in ("ne_10m_lakes", "ne_10m_lakes_europe") for f in geo.load(name) for p in geo.polygons(f)]
    geo.fill_polygons(grid, lakes, 0, img=None)
    for poly in lakes:
        px = grid.to_px(poly[0])
        if len(px) >= 3:
            d.polygon([tuple(p) for p in px], fill=(40, 70, 120))
    for name in ("ne_10m_rivers_lake_centerlines", "ne_10m_rivers_europe"):
        for f in geo.load(name):
            sr = f["properties"].get("scalerank", 10)
            for ln in geo.lines(f):
                px = grid.to_px(ln)
                d.line([tuple(p) for p in px], fill=(30, 60, 200), width=3 if sr <= 4 else 2 if sr <= 7 else 1)
    nroad = 0
    for f in geo.load("ne_10m_roads"):
        p = f["properties"]
        if p.get("continent") not in ("Europe", "Asia", "Africa"):
            continue
        if p.get("type") not in ("Major Highway", "Secondary Highway"):
            continue
        for ln in geo.lines(f):
            px = grid.to_px(ln)
            d.line([tuple(q) for q in px], fill=(90, 50, 20) if p["type"] == "Major Highway" else (140, 100, 60),
                   width=2 if p["type"] == "Major Highway" else 1)
            nroad += 1
    towns = cities.even_towns(land, grid)
    for t in towns:
        cx, cy = grid.to_px(np.array([[t.x, t.y]]))[0]
        r = (9, 7, 5, 4)[t.rank]
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(200, 20, 20) if t.capital else (20, 20, 20))
    C.BUILD.mkdir(parents=True, exist_ok=True)
    img.save(C.BUILD / "preview.png")
    img.resize((grid.cols // 3, grid.rows // 3), Image.LANCZOS).save(C.BUILD / "preview_small.png")
    print(f"grid {grid.cols} x {grid.rows}, land {land.mean():.1%}, road lines {nroad}, towns {len(towns)} "
          f"(capitals {sum(t.capital for t in towns)})")
    print("countries without a sector:", sorted(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
