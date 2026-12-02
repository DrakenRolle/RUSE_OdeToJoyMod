"""The v2 map's groundwork, kept between runs in build/v2_*: the relief (with the big rivers cut in), the real
elevation on its grid, the land cover, the ~60 towns and the hex plan (ddaytiles, hexplan). `prepare()` makes what is
missing or stale."""
from __future__ import annotations

import pickle
import time

import numpy as np
from PIL import Image

from . import cities, geo, hexplan, landcover, relief
from . import config as C
from . import rivers as RV

HQ_TOWNS = ["London", "Paris", "Madrid", "Rome", "Berlin", "Warsaw", "Vienna", "Moscow"]
FILES = {k: C.BUILD / f"v2_{k}" for k in ("height.npy", "landfrac.npy", "rivers.pkl", "lc.npy", "plan.pkl",
                                          "elev.npy")}


class Prep:
    height: np.ndarray       # game metres over the sea, north row first, rivers carved
    frac: np.ndarray         # land fraction (the high lakes land: relief.fill_high_lakes)
    elev: np.ndarray         # real metres over the sea (sea floor negative), float32, the relief's grid, north row
                             # first, averaged over each sample (relief.real_elevation; the lakes made land keep the
                             # data's own, their surface)
    land: np.ndarray
    rivers: list
    lc: np.ndarray           # land cover classes on the relief grid
    towns: list
    plan: hexplan.Plan


def prepare(log=print, fresh: bool = False, replan: bool = False) -> Prep:
    t0 = time.time()
    C.BUILD.mkdir(parents=True, exist_ok=True)       # (a fresh clone has no build/ yet)
    p = Prep()
    if fresh or not all(FILES[k].exists() for k in ("height.npy", "landfrac.npy", "rivers.pkl")):
        real = relief.real_elevation()
        h, frac = relief.make(log=log, lakes_as_land=False, real=real)
        np.save(FILES["elev.npy"], real.astype(np.float32))
        rv = RV.select(frac >= 0.5, h, log)              # (a river through a lake made land runs on through it)
        RV.carve(rv, h, frac >= 0.5)
        np.save(FILES["height.npy"], h)
        np.save(FILES["landfrac.npy"], frac)
        FILES["rivers.pkl"].write_bytes(pickle.dumps(rv))
        replan = True
    elif not FILES["elev.npy"].exists():                 # (groundwork from before it was kept: only it is made)
        np.save(FILES["elev.npy"], relief.real_elevation().astype(np.float32))
    p.height = np.load(FILES["height.npy"])
    p.elev = np.load(FILES["elev.npy"])
    p.frac = np.load(FILES["landfrac.npy"])
    p.land = p.frac >= 0.5
    p.rivers = pickle.loads(FILES["rivers.pkl"].read_bytes())
    if fresh or not FILES["lc.npy"].exists():
        rows, cols = p.land.shape
        lc = landcover.on_grid(geo.Grid(cols // 4, rows // 4))
        np.save(FILES["lc.npy"], np.kron(lc, np.ones((4, 4), np.uint8)))
    p.lc = np.load(FILES["lc.npy"])
    g2 = geo.Grid(2250, 1500)
    land2 = np.asarray(Image.fromarray(p.land.astype(np.uint8) * 255).resize((2250, 1500))) > 127
    p.towns = cities.even_towns(land2, g2)
    if replan or not FILES["plan.pkl"].exists():
        rn = RV.near_mask(p.rivers, *p.land.shape, extra_m=8.0)
        rw = RV.near_mask(p.rivers, *p.land.shape)
        p.plan = hexplan.plan(p.land, rn, p.lc, p.height, p.towns, HQ_TOWNS, log=log, river_water=rw,
                              elev=getattr(p, "elev", None))
        FILES["plan.pkl"].write_bytes(pickle.dumps(p.plan))
    else:
        p.plan = pickle.loads(FILES["plan.pkl"].read_bytes())
    log(f"v2 groundwork ready ({time.time() - t0:.0f} s)")
    return p
