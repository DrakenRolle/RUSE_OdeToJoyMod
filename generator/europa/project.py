"""Lambert azimuthal equal-area (spherical) and the frame -> map-unit transform."""
from __future__ import annotations

import numpy as np

from . import config as C


def laea(lon, lat, lon0: float = C.LON0, lat0: float = C.LAT0, r: float = C.EARTH_R):
    """(x east, y north) km of lon/lat degrees (numbers or arrays)."""
    lam, phi = np.radians(lon), np.radians(lat)
    lam0, phi0 = np.radians(lon0), np.radians(lat0)
    cos_c = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(lam - lam0)
    k = np.sqrt(2.0 / np.maximum(1.0 + cos_c, 1e-12))
    x = r * k * np.cos(phi) * np.sin(lam - lam0)
    y = r * k * (np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(lam - lam0))
    return x, y


def inverse(x, y, lon0: float = C.LON0, lat0: float = C.LAT0, r: float = C.EARTH_R):
    """lon, lat degrees of projected (x, y) km (numbers or arrays)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    phi0 = np.radians(lat0)
    rho = np.hypot(x, y)
    c = 2.0 * np.arcsin(np.clip(rho / (2.0 * r), -1.0, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.arcsin(np.cos(c) * np.sin(phi0) + np.where(rho > 0, y * np.sin(c) * np.cos(phi0) / rho, 0.0))
        lon = np.radians(lon0) + np.arctan2(x * np.sin(c), rho * np.cos(phi0) * np.cos(c) - y * np.sin(phi0) * np.sin(c))
    return np.degrees(lon), np.degrees(lat)


def km_to_map(x, y):
    """Map units (x east, y south from the north-west corner) of projected km."""
    mx = (np.asarray(x, dtype=float) - C.X0) / (C.X1 - C.X0) * C.MAP_W
    my = (C.Y1 - np.asarray(y, dtype=float)) / (C.Y1 - C.Y0) * C.MAP_H
    return mx, my


def map_to_km(mx, my):
    x = C.X0 + np.asarray(mx, dtype=float) / C.MAP_W * (C.X1 - C.X0)
    y = C.Y1 - np.asarray(my, dtype=float) / C.MAP_H * (C.Y1 - C.Y0)
    return x, y


def lonlat_to_map(lon, lat):
    return km_to_map(*laea(lon, lat))


def map_to_lonlat(mx, my):
    return inverse(*map_to_km(mx, my))
