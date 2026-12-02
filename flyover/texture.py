"""Paint a top-down, satellite-style golf hole texture from vector features (pure numpy + Pillow)."""
import hashlib
import math
import os

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter

COL = {
    "rough": (78, 128, 56),
    "rough2": (64, 110, 46),
    "fairway": (112, 170, 70),
    "tee": (118, 176, 74),
    "fringe": (104, 166, 66),
    "green": (122, 186, 82),
    "sand": (232, 214, 170),
    "sand_lip": (150, 132, 92),
    "water_edge": (60, 120, 140),
    "water_deep": (22, 64, 104),
    "canopy": (38, 78, 34),
    "canopy_hi": (70, 112, 50),
    "path": (200, 196, 184),
}


def _noise(h, w, scale, rng):
    """Smooth value noise in [0,1], feature size ~scale pixels."""
    sh, sw = max(2, int(h / scale) + 2), max(2, int(w / scale) + 2)
    small = (rng.random((sh, sw)) * 255).astype(np.uint8)
    img = Image.fromarray(small).resize((w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def _fbm(h, w, base, rng, octaves=4):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for i in range(octaves):
        out += amp * _noise(h, w, base / (2 ** i), rng)
        tot += amp
        amp *= 0.5
    return out / tot


class Texture:
    def __init__(self, hole, ppm=4.0, margin=260, seed=3):
        self.hole = hole
        self.ppm = ppm
        minx, miny, maxx, maxy = hole.path.buffer(margin).bounds
        self.minx, self.maxy = minx, maxy
        self.w = int((maxx - minx) * ppm)
        self.h = int((maxy - miny) * ppm)
        self.rng = np.random.default_rng(seed)
        self.image = None

    # world meters -> texture pixels
    def px(self, x, y):
        return (x - self.minx) * self.ppm, (self.maxy - y) * self.ppm

    def _mask(self, geoms, blur=1.2, buffer=0.0):
        im = Image.new("L", (self.w, self.h), 0)
        d = ImageDraw.Draw(im)
        for g in geoms:
            if buffer:
                g = g.buffer(buffer)
            polys = getattr(g, "geoms", [g])
            for p in polys:
                if not hasattr(p, "exterior") or p.is_empty:
                    continue
                d.polygon([self.px(x, y) for x, y in p.exterior.coords], fill=255)
                for hole in p.interiors:
                    d.polygon([self.px(x, y) for x, y in hole.coords], fill=0)
        if blur:
            im = im.filter(ImageFilter.GaussianBlur(blur))
        return np.asarray(im, dtype=np.float32)[..., None] / 255.0

    def render(self):
        h, w, rng, ppm = self.h, self.w, self.rng, self.ppm
        hole = self.hole
        feats = lambda k: [f.geom for f in hole.of(k)]  # noqa: E731

        # main axis of play, for mowing stripes
        (x0, y0), (x1, y1) = hole.path.coords[0], hole.path.coords[-1]
        ang = math.atan2(y1 - y0, x1 - x0)
        ux, uy = math.cos(ang), math.sin(ang)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wx = xx / ppm
        wy = -yy / ppm
        along = wx * ux + wy * uy
        across = -wx * uy + wy * ux

        n1 = _fbm(h, w, 60 * ppm, rng)[..., None]
        grain = _noise(h, w, 1.5, rng)[..., None]

        def tint(rgb, var=0.12, g=0.06):
            c = np.array(rgb, np.float32)[None, None, :]
            return c * (1 - var / 2 + var * n1) * (1 - g / 2 + g * grain)

        img = tint(COL["rough"], 0.25, 0.10)
        patches = _fbm(h, w, 25 * ppm, rng)[..., None]
        img = img * (1 - 0.35 * (patches > 0.55)) + np.array(COL["rough2"], np.float32) * 0.35 * (patches > 0.55)

        # fairway with mowing stripes
        fw = self._mask(feats("fairway"), blur=2.0)
        stripes = ((np.floor(across / 9.0) % 2) * 2 - 1)[..., None]
        fcol = tint(COL["fairway"], 0.10, 0.05) * (1 + 0.055 * stripes)
        img = img * (1 - fw) + fcol * fw
        # first cut / soft edge
        edge = self._mask(feats("fairway"), blur=6.0, buffer=2.0)
        img = img * (1 - 0.15 * np.clip(edge - fw, 0, 1)) + 0.0

        for kind in ("tee",):
            mk = self._mask(feats(kind), blur=1.0)
            img = img * (1 - mk) + tint(COL["tee"], 0.06, 0.04) * (1 + 0.04 * stripes) * mk

        greens = feats("green")
        fr = self._mask(greens, blur=1.5, buffer=3.0)
        img = img * (1 - fr) + tint(COL["fringe"], 0.08, 0.04) * fr
        gm = self._mask(greens, blur=1.0)
        gstr = ((np.floor((along + across) / 3.5) % 2) * 2 - 1)[..., None]
        img = img * (1 - gm) + tint(COL["green"], 0.06, 0.03) * (1 + 0.035 * gstr) * gm

        # water: depth gradient from edge
        water = feats("water") + feats("ocean")
        if water:
            wm = self._mask(water, blur=1.2)
            deep = self._mask(water, blur=10 * ppm / 4)
            depth = np.clip((deep - 0.5) * 2.2, 0, 1)
            wc = (np.array(COL["water_edge"], np.float32) * (1 - depth) + np.array(COL["water_deep"], np.float32) * depth)
            ripple = _noise(h, w, 4 * ppm, rng)[..., None]
            wc = wc * (0.92 + 0.16 * ripple)
            bank = self._mask(water, blur=2.0, buffer=1.5)
            img = img * (1 - 0.35 * np.clip(bank - wm, 0, 1))
            img = img * (1 - wm) + wc * wm

        # bunkers: sand with darker lip and a shadow on one side
        bunkers = feats("bunker")
        if bunkers:
            bm = self._mask(bunkers, blur=0.8)
            inner = self._mask(bunkers, blur=3.0 * ppm / 4, buffer=-0.8)
            sand = tint(COL["sand"], 0.08, 0.10)
            lip = np.clip(bm - inner, 0, 1)
            shadow = np.roll(np.roll(bm, int(1.2 * ppm), 0), int(1.2 * ppm), 1)
            img = img * (1 - 0.25 * np.clip(shadow - bm, 0, 1))
            img = img * (1 - bm) + sand * bm
            img = img * (1 - 0.45 * lip) + np.array(COL["sand_lip"], np.float32) * 0.45 * lip

        paths = feats("cartpath")
        if paths:
            pm = self._mask(paths, blur=0.8)
            img = img * (1 - pm) + tint(COL["path"], 0.06, 0.06) * pm

        img = np.clip(img, 0, 255)
        base = Image.fromarray(img.astype(np.uint8))
        self._trees(base, feats("woods"))
        self.image = base
        return base

    def _trees(self, im, woods):
        """Scatter shaded tree canopies (with cast shadows) inside wooded areas."""
        if not woods:
            return
        rng = np.random.default_rng(11)
        shadow = Image.new("L", im.size, 0)
        canopy = Image.new("RGBA", im.size, (0, 0, 0, 0))
        sd, cd = ImageDraw.Draw(shadow), ImageDraw.Draw(canopy)
        from shapely.geometry import Point
        from shapely.prepared import prep
        for g in woods:
            pg = prep(g)
            minx, miny, maxx, maxy = g.bounds
            n = int(g.area / 30) + 3
            xs = rng.uniform(minx, maxx, n * 2)
            ys = rng.uniform(miny, maxy, n * 2)
            pts = [(x, y) for x, y in zip(xs, ys) if pg.contains(Point(x, y))][:n]
            for x, y in sorted(pts, key=lambda p: -p[1]):
                r = rng.uniform(3.0, 6.0) * self.ppm
                px, py = self.px(x, y)
                off = r * 0.7
                sd.ellipse([px - r + off, py - r + off, px + r + off, py + r + off], fill=150)
                base = np.array([34, 72, 30]) + rng.integers(-8, 10, 3)
                cd.ellipse([px - r, py - r, px + r, py + r], fill=tuple(int(c) for c in base) + (255,))
                hr = r * 0.55
                hi = tuple(int(min(255, c + 30)) for c in base) + (200,)
                cd.ellipse([px - r * 0.75, py - r * 0.75, px - r * 0.75 + hr * 1.6, py - r * 0.75 + hr * 1.6], fill=hi)
        shadow = shadow.filter(ImageFilter.GaussianBlur(self.ppm * 1.2))
        dark = Image.new("RGB", im.size, (20, 40, 18))
        im.paste(Image.composite(dark, im, shadow), (0, 0))
        im.paste(canopy, (0, 0), canopy)


# --------------------------------------------------------------------------- real aerial photos

USGS_URL = ("https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage")
CACHE = os.path.join(os.path.dirname(__file__), "..", ".cache", "imagery")


class ImageryTexture(Texture):
    """Real aerial photography from USGS NAIP (public domain, United States only, free)."""

    source_credit = "Imagery: USGS NAIP"
    draw_dist = 800

    def __init__(self, hole, ppm=3.0, margin=480, **kw):
        super().__init__(hole, ppm=ppm, margin=margin, **kw)
        # the export service caps images at 4000px per side
        scale = min(1.0, 4000 / max(self.w, self.h))
        if scale < 1:
            self.ppm *= scale
            self.w, self.h = int(self.w * scale), int(self.h * scale)

    def render(self):
        proj = self.hole.proj
        miny = self.maxy - self.h / self.ppm
        maxx = self.minx + self.w / self.ppm
        lon0, lat0 = proj.to_lonlat(self.minx, miny)
        lon1, lat1 = proj.to_lonlat(maxx, self.maxy)
        key = hashlib.md5(f"{lon0:.6f},{lat0:.6f},{lon1:.6f},{lat1:.6f},{self.w},{self.h}".encode()).hexdigest()
        os.makedirs(CACHE, exist_ok=True)
        path = os.path.join(CACHE, key + ".jpg")
        if not os.path.exists(path):
            r = requests.get(USGS_URL, params={
                "bbox": f"{lon0},{lat0},{lon1},{lat1}", "bboxSR": 4326, "imageSR": 4326,
                "size": f"{self.w},{self.h}", "format": "jpg", "f": "image"}, timeout=180)
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
                raise RuntimeError(f"USGS imagery request failed ({r.status_code})")
            with open(path, "wb") as f:
                f.write(r.content)
        im = Image.open(path).convert("RGB").resize((self.w, self.h))
        arr = np.asarray(im, np.float32)
        if arr.std() < 8 or arr.mean() > 245:
            raise RuntimeError("No USGS imagery here (it only covers the United States).")
        # NAIP looks hazy straight out of the server: lift contrast and saturation a little
        mean = arr.mean(axis=(0, 1), keepdims=True)
        arr = (arr - mean) * 1.18 + mean
        grey = arr.mean(axis=2, keepdims=True)
        arr = grey + (arr - grey) * 1.25
        self.image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return self.image


def make_texture(hole, imagery="auto", log=print):
    """imagery: 'usgs' (real photo), 'painted' (stylized), or 'auto' (photo, falling back to painted)."""
    if imagery in ("usgs", "auto"):
        try:
            t = ImageryTexture(hole)
            t.render()
            return t
        except Exception as e:  # noqa: BLE001
            if imagery == "usgs":
                raise
            log(f"  aerial imagery unavailable ({e}); using painted map")
    t = Texture(hole)
    t.source_credit = ""
    t.render()
    return t
