"""Real ground elevation for a hole (free, public data).

1. USGS 3DEP elevation service (public domain; 1 m lidar in many US areas)
2. Fallback: AWS Terrain Tiles (open data, built largely from USGS 3DEP in the US; worldwide coverage)
"""
import hashlib
import io
import math
import os

import numpy as np
import requests
from PIL import Image

CACHE = os.path.join(os.path.dirname(__file__), "..", ".cache", "elevation")
USGS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
TILES = "https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png"
UA = {"User-Agent": "flyover-studio/0.1"}


def _usgs(lon0, lat0, lon1, lat1, w, h):
    r = requests.get(USGS, params={
        "bbox": f"{lon0},{lat0},{lon1},{lat1}", "bboxSR": 4326, "imageSR": 4326, "size": f"{w},{h}",
        "format": "tiff", "pixelType": "F32", "interpolation": "RSP_BilinearInterpolation", "f": "image"},
        timeout=90, headers=UA)
    if r.status_code != 200 or "tif" not in r.headers.get("content-type", ""):
        raise RuntimeError(f"USGS elevation HTTP {r.status_code}")
    a = np.asarray(Image.open(io.BytesIO(r.content)), np.float32)
    if a.shape != (h, w) or not np.isfinite(a).any():
        raise RuntimeError("USGS elevation returned no data")
    return a


def _tile(z, x, y):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"t{z}_{x}_{y}.png")
    if not os.path.exists(path):
        r = requests.get(TILES.format(z=z, x=x, y=y), timeout=60, headers=UA)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    a = np.asarray(Image.open(path).convert("RGB"), np.float32)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def _tiles(lons, lats, z=15):
    n = 2 ** z
    gx = (lons + 180) / 360 * n
    gy = (1 - np.arcsinh(np.tan(np.radians(lats))) / math.pi) / 2 * n
    x0, x1 = int(gx.min()), int(gx.max())
    y0, y1 = int(gy.min()), int(gy.max())
    mosaic = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            mosaic[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = _tile(z, tx, ty)
    return _bilinear(mosaic, (gx - x0) * 256 - 0.5, (gy - y0) * 256 - 0.5)


def _bilinear(a, px, py):
    px = np.clip(px, 0, a.shape[1] - 1.001)
    py = np.clip(py, 0, a.shape[0] - 1.001)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = px - x0, py - y0
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
            + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)


class Terrain:
    """Height grid over the hole area, in local meters (x east, y north)."""

    def __init__(self, hole, minx, miny, maxx, maxy, spacing=3.0, log=print):
        self.minx, self.miny, self.spacing = minx, miny, spacing
        self.nx = int((maxx - minx) / spacing) + 1
        self.ny = int((maxy - miny) / spacing) + 1
        proj = hole.proj
        xs = minx + np.arange(self.nx) * spacing
        ys = miny + np.arange(self.ny) * spacing
        lon0, lat0 = proj.to_lonlat(minx, miny)
        lon1, lat1 = proj.to_lonlat(xs[-1], ys[-1])
        key = hashlib.md5(f"{lon0:.6f},{lat0:.6f},{lon1:.6f},{lat1:.6f},{self.nx},{self.ny}".encode()).hexdigest()
        os.makedirs(CACHE, exist_ok=True)
        path = os.path.join(CACHE, key + ".npy")
        self.source = "cache"
        if os.path.exists(path):
            grid = np.load(path)
            src = path + ".source"
            self.source = open(src).read().strip() if os.path.exists(src) else "AWS Terrain Tiles"
        else:
            try:
                grid = _usgs(lon0, lat0, lon1, lat1, self.nx, self.ny)[::-1]  # north-up -> row 0 = south
                self.source = "USGS 3DEP"
            except Exception as e:  # noqa: BLE001
                log(f"  USGS elevation unavailable ({e}); using AWS Terrain Tiles")
                LON, LAT = np.meshgrid(np.linspace(lon0, lon1, self.nx), np.linspace(lat0, lat1, self.ny))
                grid = _tiles(LON, LAT).astype(np.float32)
                self.source = "AWS Terrain Tiles"
            np.save(path, grid)
            with open(path + ".source", "w") as f:
                f.write(self.source)
        grid = np.where(np.isfinite(grid), grid, 0)
        # flatten the sea: anything at/below sea level becomes a flat water surface
        grid = np.maximum(grid, -0.5)
        # heights relative to the tee, so the tee sits at z = 0
        self.grid = grid
        tee = hole.tee
        self.base = 0.0
        self.base = float(self.height(tee.x, tee.y))
        self.grid = grid - self.base

    def height(self, x, y):
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        return _bilinear(self.grid, (x - self.minx) / self.spacing, (y - self.miny) / self.spacing)

    def max_around(self, x, y, r=40.0):
        """Highest ground within r meters (keeps the camera from clipping into hills)."""
        offs = [(0, 0), (r, 0), (-r, 0), (0, r), (0, -r), (r * .7, r * .7), (-r * .7, r * .7),
                (r * .7, -r * .7), (-r * .7, -r * .7)]
        return float(max(self.height(x + dx, y + dy) for dx, dy in offs))
