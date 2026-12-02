"""Render a narrated 3D flyover of one hole to MP4 (vertical 9:16 or horizontal 16:9)."""
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import voice as voicemod
from .strategy import point_at
from .texture import COL, Texture, make_texture

FORMATS = {"vertical": (1080, 1920), "horizontal": (1920, 1080), "square": (1080, 1080)}
SKY_TOP, SKY_BOT, HAZE = (96, 150, 214), (196, 220, 240), (205, 222, 232)
ACCENT = (255, 214, 0)

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
_font_cache = {}


def font(size):
    if size in _font_cache:
        return _font_cache[size]
    env = os.environ.get("FLYOVER_FONT")
    for p in ([env] if env else []) + FONT_CANDIDATES:
        if p and os.path.exists(p):
            f = ImageFont.truetype(p, size)
            break
    else:
        f = ImageFont.load_default(size=size)
    _font_cache[size] = f
    return f


# --------------------------------------------------------------------------- camera

class Camera:
    def __init__(self, W, H, vfov_deg=62):
        self.W, self.H = W, H
        self.f = (H / 2) / math.tan(math.radians(vfov_deg) / 2)
        if W > H:  # keep a similar horizontal feel on landscape
            self.f = (H / 2) / math.tan(math.radians(vfov_deg * 0.8) / 2)

    def set(self, x, y, z, yaw, pitch_deg):
        self.c = np.array([x, y, z], float)
        p = math.radians(pitch_deg)
        dx, dy = math.cos(yaw), math.sin(yaw)
        self.fwd = np.array([math.cos(p) * dx, math.cos(p) * dy, -math.sin(p)])
        self.right = np.array([dy, -dx, 0.0])
        self.up = np.cross(self.right, self.fwd)
        self.pitch = p

    def project(self, pts):
        """pts: (N,3) world -> (N,2) screen, depth (N,)"""
        d = np.asarray(pts, float) - self.c
        xc, yc, zc = d @ self.right, d @ self.up, d @ self.fwd
        zc_safe = np.where(zc > 0.5, zc, 0.5)
        u = self.W / 2 + self.f * xc / zc_safe
        v = self.H / 2 - self.f * yc / zc_safe
        return np.stack([u, v], 1), zc

    def ground(self, u, v):
        ray = self.fwd + ((u - self.W / 2) / self.f) * self.right - ((v - self.H / 2) / self.f) * self.up
        t = -self.c[2] / ray[2]
        return self.c[0] + t * ray[0], self.c[1] + t * ray[1]

    def row_for_distance(self, dist):
        ang = math.atan2(self.c[2], dist)  # angle below horizontal
        return self.H / 2 + self.f * math.tan(ang - self.pitch)


def _homography(src, dst):
    """Coefficients mapping dst(output) -> src(input) for PIL PERSPECTIVE."""
    A, b = [], []
    for (x, y), (X, Y) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -X * x, -X * y]); b.append(X)
        A.append([0, 0, 0, x, y, 1, -Y * x, -Y * y]); b.append(Y)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


# --------------------------------------------------------------------------- timeline

def smooth(arr, sigma):
    if sigma < 1:
        return arr
    k = np.arange(-int(3 * sigma), int(3 * sigma) + 1)
    w = np.exp(-(k ** 2) / (2 * sigma ** 2))
    w /= w.sum()
    pad = len(k) // 2
    a = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(a, w, mode="valid")


def caption_chunks(text, start, dur, max_words=3, max_chars=18):
    words, chunks, cur = text.split(), [], []
    for w in words:
        if cur and (len(cur) >= max_words or len(" ".join(cur + [w])) > max_chars):
            chunks.append(cur)
            cur = []
        cur.append(w)
        if w.endswith((".", ",", ":", "?", "!")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    total = sum(len(" ".join(c)) + 3 for c in chunks) or 1
    out, t = [], start
    for c in chunks:
        d = dur * (len(" ".join(c)) + 3) / total
        out.append((t, t + d, " ".join(c)))
        t += d
    return out


class Timeline:
    def __init__(self, plan, seg_durations, fps, gap=0.35, lead=0.4, tail=1.2):
        self.fps = fps
        self.starts, t = [], lead
        for d in seg_durations:
            self.starts.append(t)
            t += d + gap
        self.durs = list(seg_durations)
        self.total = t + tail
        self.n = int(self.total * fps)
        hole = plan.hole
        segs = plan.segments
        # keyframes (time, along, height, pitch)
        kt, ka, kh, kp = [0.0], [segs[0].cam_from], [segs[0].height[0]], [segs[0].pitch[0]]
        for s, st, d in zip(segs, self.starts, self.durs):
            end = st + d + gap
            kt.append(end); ka.append(s.cam_to); kh.append(s.height[1]); kp.append(s.pitch[1])
        kt[-1] = self.total
        ts = np.arange(self.n) / fps
        along = np.interp(ts, kt, ka)
        height = np.interp(ts, kt, kh)
        pitch = np.interp(ts, kt, kp)
        sig = fps * 0.9
        self.along, self.height, self.pitch = smooth(along, sig), smooth(height, sig), smooth(pitch, sig)
        L = hole.length_m
        cams = []
        for a, hgt, pt in zip(self.along, self.height, self.pitch):
            x, y = point_at(hole.path, a)
            look = min(a + 170, L)
            tx, ty = point_at(hole.path, look)
            if math.hypot(tx - x, ty - y) < 30:
                tx, ty = hole.pin.x, hole.pin.y
            cams.append([x, y, hgt, math.atan2(ty - y, tx - x), pt])
        cams = np.array(cams)
        yaw = np.unwrap(cams[:, 3])
        cams[:, 3] = smooth(yaw, fps * 0.6)
        # pull the camera back so it looks *at* the path point rather than standing on it
        back = cams[:, 2] / np.tan(np.radians(cams[:, 4] + 8)) * 0.85
        cams[:, 0] -= np.cos(cams[:, 3]) * back
        cams[:, 1] -= np.sin(cams[:, 3]) * back
        self.cams = cams
        self.captions = []
        for s, st, d in zip(segs, self.starts, self.durs):
            self.captions += caption_chunks(s.text, st, d)
        # ball flights: tee -> aim(s) -> pin, each launched as its segment starts talking
        pts = [(hole.tee.x, hole.tee.y)] + list(plan.aims) + [(hole.pin.x, hole.pin.y)]
        keys = [s.key for s in segs]
        order = [k for k in ("target", "layup", "approach") if k in keys]
        self.shots = []
        for k, key in enumerate(order[: len(pts) - 1]):
            a, b = pts[k], pts[k + 1]
            if key == "approach":
                a = pts[-2]
            dist = math.dist(a, b)
            st = self.starts[keys.index(key)] + 0.5
            self.shots.append({"start": st, "dur": 1.6 + dist / 160.0, "a": a, "b": b, "dist": dist})
        # slide the camera off to one side while a ball is in the air, so the arc reads in profile
        side = 1.0
        oc = [f for f in plan.hole.of("ocean", "water")]
        if oc:
            from .strategy import lateral_of
            from shapely.geometry import Point as _P
            lat_sum = sum(lateral_of(hole.path, _P(f.geom.representative_point()))[1] for f in oc)
            side = -1.0 if lat_sum > 0 else 1.0  # stay over land, away from the water
        lat = np.zeros(self.n)
        ts = np.arange(self.n) / fps
        for sh in self.shots:
            lat[(ts > sh["start"] - 1.0) & (ts < sh["start"] + sh["dur"] + 1.2)] = 55.0 * side
        lat = smooth(lat, fps * 0.7)
        yaw = self.cams[:, 3]
        self.cams[:, 0] += np.sin(yaw) * lat
        self.cams[:, 1] += -np.cos(yaw) * lat
        self.cams[:, 3] = yaw + np.arctan2(lat, 260.0)

    def segment_at(self, t):
        idx = 0
        for i, st in enumerate(self.starts):
            if t >= st - 0.2:
                idx = i
        return idx


# --------------------------------------------------------------------------- frame renderer

class FrameRenderer:
    def __init__(self, plan, tex: Texture, W, H, handle="", attribution="", background=False):
        self.plan, self.tex, self.W, self.H = plan, tex, W, H
        self.handle, self.attribution = handle, attribution
        self.background = background
        self.cam = Camera(W, H)
        arr = np.asarray(tex.image.resize((32, 32)), np.float32).reshape(-1, 3)
        self.rough = tuple(int(v) for v in arr.mean(0))
        self.draw_dist = getattr(tex, "draw_dist", 1500)
        self.mips = [tex.image]
        im = tex.image
        for _ in range(3):
            im = im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BOX)
            self.mips.append(im)
        sky = np.zeros((H, W, 3), np.float32)
        g = np.linspace(0, 1, H)[:, None, None]
        sky[:] = np.array(SKY_TOP) * (1 - g) + np.array(SKY_BOT) * g
        self.sky = Image.fromarray(sky.astype(np.uint8))
        grad = np.linspace(255, 0, 512).astype(np.uint8)[:, None].repeat(W, 1)
        self.haze_mask = Image.fromarray(grad, "L")
        self.haze = Image.new("RGB", (W, 512), HAZE)
        self.vertical = H > W
        s = min(W, H) / 1080
        self.s = s
        self.f_cap = font(int(78 * s))
        self.f_label = font(int(34 * s))
        self.f_head = font(int(40 * s))
        self.f_small = font(int(24 * s))
        self.f_title = font(int(96 * s))
        # plan polyline in world coords
        hole = plan.hole
        pts = [(hole.tee.x, hole.tee.y)] + list(plan.aims) + [(hole.pin.x, hole.pin.y)]
        self.plan_pts = pts

    # ---- ground
    def ground(self, img):
        cam, W, H = self.cam, self.W, self.H
        v_top = int(max(0, min(H - 2, math.ceil(cam.row_for_distance(self.draw_dist)))))
        img.paste(self.sky, (0, 0))
        ppm = self.tex.ppm
        # mip level per row band, from texel footprint
        rows = [v_top]
        levels = []
        prev = None
        for v in range(v_top, H, 8):
            gx0, gy0 = cam.ground(W / 2, v)
            gx1, gy1 = cam.ground(W / 2, v + 1)
            gx2, gy2 = cam.ground(W / 2 + 1, v)
            fv = math.hypot(gx1 - gx0, gy1 - gy0) * ppm
            fh = math.hypot(gx2 - gx0, gy2 - gy0) * ppm
            lvl = int(max(0, min(3, math.floor(math.log2(max(1e-6, math.sqrt(fv * fh)) * 1.1)))))
            if prev is None:
                prev = lvl
            elif lvl != prev:
                rows.append(v)
                levels.append(prev)
                prev = lvl
        levels.append(prev if prev is not None else 0)
        rows.append(H)
        for (y0, y1), lvl in zip(zip(rows[:-1], rows[1:]), levels):
            if y1 - y0 < 1:
                continue
            k = 2 ** lvl
            dst = [(0, 0), (W, 0), (W, y1 - y0), (0, y1 - y0)]
            src = []
            for (u, v) in [(0, y0), (W, y0), (W, y1), (0, y1)]:
                gx, gy = cam.ground(u, v)
                px, py = self.tex.px(gx, gy)
                src.append((px / k, py / k))
            coeffs = _homography(src, dst)
            band = self.mips[lvl].transform((W, y1 - y0), Image.PERSPECTIVE, coeffs, Image.BILINEAR,
                                            fillcolor=self.rough)
            img.paste(band, (0, y0))
        hh = min(int(H * 0.22), H - v_top)
        if v_top > 0 and hh > 0:
            mask = self.haze_mask.resize((W, hh))
            img.paste(self.haze.crop((0, 0, W, hh)), (0, v_top), mask)
        return v_top

    # ---- helpers
    def hz(self, x, y):
        """Ground height under (x, y). Flat for the 2D renderer; real terrain in the 3D one."""
        return np.zeros_like(np.asarray(x, float))

    def proj(self, pts, z=0.0):
        arr = np.array([[x, y, z] for x, y in pts], float)
        arr[:, 2] += self.hz(arr[:, 0], arr[:, 1])
        return self.cam.project(arr)

    def lift(self, tl):
        """Per-frame camera height offset so it flies over the terrain, smoothed."""
        if getattr(self, "_lift", None) is None or len(self._lift) != len(tl.cams):
            if not hasattr(self, "terrain"):
                self._lift = np.zeros(len(tl.cams))
            else:
                raw = np.array([max(self.terrain.max_around(x, y, 60), 0.0) for x, y in tl.cams[:, :2]])
                self._lift = smooth(raw, tl.fps * 1.0)
        return self._lift

    def _polyline(self, d, pts, width, fill, progress=1.0):
        pts = np.array(pts, float)
        seg_len = np.hypot(*np.diff(pts, axis=0).T)
        total = seg_len.sum() * progress
        dense = []
        acc = 0.0
        for (a, b), L in zip(zip(pts[:-1], pts[1:]), seg_len):
            n = max(2, int(L / 2.5))
            for i in range(n + 1):
                if acc + L * i / n > total:
                    break
                dense.append(a + (b - a) * i / n)
            acc += L
            if acc > total:
                break
        if len(dense) < 2:
            return
        uv, z = self.proj(dense, 0.3)
        run = []
        for (u, v), zz in zip(uv, z):
            if zz > 2 and -2000 < u < 4000 and -2000 < v < 5000:
                run.append((u, v))
            else:
                if len(run) > 1:
                    d.line(run, fill=fill, width=width, joint="curve")
                run = []
        if len(run) > 1:
            d.line(run, fill=fill, width=width, joint="curve")

    def _ring(self, d, center, radius, fill, outline, width):
        ang = np.linspace(0, 2 * np.pi, 40)
        pts = [(center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)) for a in ang]
        uv, z = self.proj(pts, 0.2)
        if (z < 70).any():
            return
        poly = [tuple(p) for p in uv]
        d.polygon(poly, fill=fill)
        d.line(poly + [poly[0]], fill=outline, width=width)

    def _tracer(self, d, shot, t):
        """TV-style shot tracer: arc with a glowing trail, ground shadow, landing ring."""
        el = t - shot["start"]
        if el < 0:
            return
        p = min(1.0, el / shot["dur"])
        u_end = 1 - (1 - p) ** 1.35  # fast off the club, hanging at the top
        dist = shot["dist"]
        apex = min(34.0, 0.11 * dist + 4)
        us = np.linspace(0, u_end, 48)
        f = us * (1 - us) ** 0.6
        h = apex * f / 0.2926  # max of u*(1-u)^0.6
        (ax, ay), (bx, by) = shot["a"], shot["b"]
        xs, ys = ax + (bx - ax) * us, ay + (by - ay) * us
        gz0 = self.hz(xs, ys)
        za, zb = float(self.hz(ax, ay)), float(self.hz(bx, by))
        air = np.stack([xs, ys, za + (zb - za) * us + h], 1)
        gnd = np.stack([xs, ys, gz0 + 0.3], 1)
        uv, z = self.cam.project(air)
        guv, gz = self.cam.project(gnd)
        fade = 1.0 if p < 1 else max(0.45, 1 - (el - shot["dur"]) / 2.5)
        w = max(2, int(5 * self.s))

        def runs(points, depth):
            cur = []
            for (u, v), zz in zip(points, depth):
                if zz > 3 and -3000 < u < 5000 and -3000 < v < 6000:
                    cur.append((float(u), float(v)))
                elif len(cur) > 1:
                    yield cur
                    cur = []
                else:
                    cur = []
            if len(cur) > 1:
                yield cur

        for r in runs(guv, gz):
            d.line(r, fill=(0, 0, 0, int(70 * fade)), width=w)
        for r in runs(uv, z):
            d.line(r, fill=(255, 40, 40, int(110 * fade)), width=w * 3, joint="curve")
            d.line(r, fill=(255, 90, 70, int(230 * fade)), width=int(w * 1.6), joint="curve")
            d.line(r, fill=(255, 255, 255, int(255 * fade)), width=max(1, w // 2), joint="curve")
        if p < 1 and z[-1] > 3:
            bu, bv = uv[-1]
            r = max(3, min(14, 2600 * self.s / z[-1]))
            d.ellipse([bu - r * 2.2, bv - r * 2.2, bu + r * 2.2, bv + r * 2.2], fill=(255, 255, 255, 60))
            d.ellipse([bu - r, bv - r, bu + r, bv + r], fill=(255, 255, 255, 255))
        elif p >= 1:
            k = min(1.0, (el - shot["dur"]) / 0.6)
            rad = 3 + 10 * k
            ang = np.linspace(0, 2 * np.pi, 32)
            ring = np.stack([bx + rad * np.cos(ang), by + rad * np.sin(ang), np.full_like(ang, zb + 0.3)], 1)
            ruv, rz = self.cam.project(ring)
            if (rz > 3).all():
                d.line([tuple(q) for q in ruv] + [tuple(ruv[0])], fill=(255, 255, 255, int(255 * (1 - k) * fade)),
                       width=max(2, int(3 * self.s)))

    def _flag(self, d):
        pin = self.plan.hole.pin
        g = float(self.hz(pin.x, pin.y))
        uv, zz = self.cam.project(np.array([[pin.x, pin.y, g], [pin.x, pin.y, g + 9.0]]))
        if (zz < 2).any():
            return
        (u0, v0), (u1, v1) = uv
        if not (-100 < u0 < self.W + 100 and -100 < v0 < self.H + 100):
            return
        w = max(2, int(abs(v0 - v1) * 0.05))
        d.line([(u0, v0), (u1, v1)], fill=(250, 250, 250), width=w)
        fl = abs(v0 - v1) * 0.42
        d.polygon([(u1, v1), (u1 + fl, v1 + fl * 0.25), (u1, v1 + fl * 0.5)], fill=(230, 40, 40))
        d.ellipse([u0 - w * 2, v0 - w, u0 + w * 2, v0 + w], fill=(30, 30, 30))

    def _pill(self, d, xy, text, fnt, fill=(15, 15, 15, 215), color=(255, 255, 255), pad=None, anchor="mm"):
        pad = pad or int(16 * self.s)
        x0, y0, x1, y1 = d.textbbox(xy, text, font=fnt, anchor=anchor)
        box = [x0 - pad, y0 - pad * 0.7, x1 + pad, y1 + pad * 0.7]
        d.rounded_rectangle(box, radius=int((box[3] - box[1]) / 2), fill=fill)
        d.text(xy, text, font=fnt, fill=color, anchor=anchor)
        return box

    def _label(self, d, lab, alpha):
        uv, z = self.proj([(lab["x"], lab["y"])])
        if z[0] < 3:
            return
        u, v = uv[0]
        if not (0 < u < self.W and 0 < v < self.H * 1.05):
            return
        lift = 150 * self.s
        ux = min(max(u, 210 * self.s), self.W - 210 * self.s)
        ly = max(v - lift, self.H * (0.15 if self.vertical else 0.16))
        bw, bh = d.textlength(lab["text"], font=self.f_label) / 2 + 30 * self.s, 34 * self.s
        for _ in range(8):
            hit = [b for b in self._boxes if abs(b[0] - ux) < b[2] + bw and abs(b[1] - ly) < bh * 2]
            if not hit:
                break
            ly = max(b[1] for b in hit) + bh * 2.1
        self._boxes.append((ux, ly, bw))
        a = int(255 * alpha)
        d.line([(u, v), (ux, ly)], fill=(255, 255, 255, a), width=max(2, int(4 * self.s)))
        r = 9 * self.s
        d.ellipse([u - r, v - r, u + r, v + r], fill=ACCENT + (a,))
        self._pill(d, (ux, ly), lab["text"], self.f_label, fill=(12, 12, 12, int(215 * alpha)),
                   color=(255, 255, 255, a))

    def _caption(self, d, text):
        y = self.H * (0.66 if self.vertical else 0.82)
        stroke = int(8 * self.s)
        d.text((self.W / 2, y), text.upper(), font=self.f_cap, fill=(255, 255, 255), anchor="mm",
               stroke_width=stroke, stroke_fill=(0, 0, 0), align="center")

    # ---- full frame
    def render(self, i, tl: Timeline, bg_frame=None):
        t = i / tl.fps
        x, y, z, yaw, pitch = tl.cams[i]
        self.cam.set(x, y, z + self.lift(tl)[i], yaw, pitch)
        if bg_frame is not None:
            img = bg_frame.copy()
        else:
            img = Image.new("RGB", (self.W, self.H))
            self.ground(img)
        ov = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        si = tl.segment_at(t)
        seg = self.plan.segments[si]
        st = tl.starts[si]
        hole = self.plan.hole

        if bg_frame is None:
            # strategy line + target rings
            first_plan = next((k for k, s in enumerate(self.plan.segments) if s.show_plan), None)
            if first_plan is not None and si >= first_plan:
                prog = 1.0 if si > first_plan else min(1.0, (t - tl.starts[first_plan]) / 1.6)
                self._polyline(d, self.plan_pts, max(4, int(10 * self.s)), (0, 0, 0, 90), prog)
                self._polyline(d, self.plan_pts, max(3, int(6 * self.s)), ACCENT + (255,), prog)
                for k, aim in enumerate(self.plan.aims):
                    seg_dist = sum(math.dist(self.plan_pts[j], self.plan_pts[j + 1]) for j in range(k + 1))
                    total = sum(math.dist(self.plan_pts[j], self.plan_pts[j + 1])
                                for j in range(len(self.plan_pts) - 1))
                    if prog * total >= seg_dist - 1:
                        self._ring(d, aim, 14, (255, 214, 0, 60), (255, 214, 0, 230), max(2, int(4 * self.s)))
            self._flag(d)
            for shot in tl.shots:
                self._tracer(d, shot, t)
            fade = min(1.0, max(0.0, (t - st) / 0.35))
            self._boxes = []
            for lab in seg.labels:
                self._label(d, lab, fade)
        else:
            # no 3D projection over external footage: show the callouts as a stacked card
            fade = min(1.0, max(0.0, (t - st) / 0.35))
            yb = self.H * (0.30 if self.vertical else 0.25)
            for k, lab in enumerate(seg.labels[:4]):
                self._pill(d, (self.W / 2, yb + k * 70 * self.s), lab["text"], self.f_label,
                           fill=(12, 12, 12, int(215 * fade)), color=(255, 255, 255, int(255 * fade)))

        # header bar
        top = int(self.H * (0.07 if self.vertical else 0.05))
        head = f"HOLE {hole.number}  ·  PAR {hole.par}  ·  {hole.yards} YDS"
        self._pill(d, (self.W / 2, top), head, self.f_head, fill=(12, 12, 12, 200))
        if self.attribution:
            d.text((self.W / 2, top + 52 * self.s), self.attribution, font=self.f_small,
                   fill=(255, 255, 255, 200), anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 160))
        if self.handle:
            d.text((self.W / 2, top + 84 * self.s), self.handle, font=self.f_small, fill=(255, 255, 255, 220),
                   anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 160))

        # intro title card
        if t < tl.starts[0] + 2.6:
            a = 1.0 if t < tl.starts[0] + 2.1 else max(0.0, 1 - (t - tl.starts[0] - 2.1) / 0.5)
            cy = self.H * 0.40
            d.text((self.W / 2, cy), hole.course_name.upper(), font=self.f_head, anchor="mm",
                   fill=(255, 255, 255, int(255 * a)), stroke_width=int(4 * self.s), stroke_fill=(0, 0, 0, int(200 * a)))
            d.text((self.W / 2, cy + 90 * self.s), f"HOLE {hole.number}", font=self.f_title, anchor="mm",
                   fill=ACCENT + (int(255 * a),), stroke_width=int(6 * self.s), stroke_fill=(0, 0, 0, int(220 * a)))

        for c0, c1, txt in tl.captions:
            if c0 <= t < c1:
                self._caption(d, txt)
                break
        img = img.convert("RGBA")
        img.alpha_composite(ov)
        return img.convert("RGB")


# --------------------------------------------------------------------------- worker plumbing
_W = {}


def _init_worker(state):
    _W.update(state)


def _work(i):
    fr, tl = _W["fr"], _W["tl"]
    return fr.render(i, tl).tobytes()


def build_audio(plan, voice: voicemod.Voice, workdir):
    clips = []
    for k, s in enumerate(plan.segments):
        clips.append(voice.synth(s.text, os.path.join(workdir, f"seg{k}.wav")))
    return clips


def mix_track(clips, tl: Timeline, path, ambience=None):
    total = np.zeros(int(tl.total * voicemod.RATE) + voicemod.RATE, np.float32)
    if ambience:
        from .sfx import soundscape
        bed = soundscape(tl.total, [(s["start"], s["dur"]) for s in tl.shots], ambience)
        total[: len(bed)] += bed[: len(total)]
    for clip, st in zip(clips, tl.starts):
        i0 = int(st * voicemod.RATE)
        total[i0:i0 + len(clip)] += clip
    peak = np.max(np.abs(total)) or 1.0
    if peak > 29000:  # keep 1 dB of headroom instead of clipping
        total *= 29000 / peak
    voicemod.write_wav(path, np.clip(total, -32768, 32767))


def render_video(plan, out_path, fmt="vertical", fps=30, voice=None, music=None, music_volume=0.12,
                 handle="", background=None, workers=None, imagery="auto", scale=1.0, sfx=True, terrain="auto",
                 log=print):
    W, H = FORMATS[fmt]
    W, H = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    voice = voice or voicemod.Voice()
    with tempfile.TemporaryDirectory() as td:
        log(f"  voice: {voice.describe()}")
        clips = build_audio(plan, voice, td)
        durs = [max(len(c) / voicemod.RATE, 2.2 if k == 0 else 1.5) for k, c in enumerate(clips)]
        tl = Timeline(plan, durs, fps)
        wav = os.path.join(td, "voice.wav")
        ambience = "ocean" if plan.hole.of("ocean") else "links"
        mix_track(clips, tl, wav, ambience if sfx else None)

        attribution = plan.hole.attribution
        if background:
            attribution = "Imagery: Google Earth" if "earth" in os.path.basename(background).lower() else ""
        tex = None
        if not background:
            log("  building ground texture...")
            tex = make_texture(plan.hole, imagery, log=log)
            if tex.source_credit:
                attribution = f"{tex.source_credit} · Map data {plan.hole.attribution}"
        gl = False
        if background:
            fr = _bg_renderer(plan, W, H, handle, attribution)
        elif terrain != "off" and getattr(tex, "source_credit", ""):
            try:
                from .render3d import GLRenderer, detect_trees
                from .terrain import Terrain
                maxx = tex.minx + tex.image.width / tex.ppm
                miny = tex.maxy - tex.image.height / tex.ppm
                log("  3D terrain: loading elevation + trees...")
                ter = Terrain(plan.hole, tex.minx, miny, maxx, tex.maxy, log=log)
                trees = detect_trees(tex, plan.hole)
                fr = GLRenderer(plan, tex, W, H, terrain=ter, trees=trees, handle=handle,
                                attribution=attribution.replace("Imagery:", "Imagery & elevation:")
                                if ter.source == "USGS 3DEP" else attribution + " · Elevation: AWS Terrain Tiles")
                # check OpenGL works in a throwaway process: never create a GL context before forking workers
                chk = subprocess.run([sys.executable, "-c", "import moderngl\ntry:\n moderngl.create_standalone_context("
                                      "backend='egl')\nexcept Exception:\n moderngl.create_standalone_context()"],
                                     capture_output=True, timeout=60)
                if chk.returncode != 0:
                    raise RuntimeError(chk.stderr.decode()[-200:])
                gl = True
                log(f"  3D terrain from {ter.source}, {len(trees)} trees")
            except Exception as e:  # noqa: BLE001
                if terrain == "on":
                    raise
                log(f"  3D unavailable ({e}); rendering flat")
                fr = FrameRenderer(plan, tex, W, H, handle=handle, attribution=attribution)
        else:
            fr = FrameRenderer(plan, tex, W, H, handle=handle, attribution=attribution)

        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-i", wav]
        if music:
            cmd += ["-stream_loop", "-1", "-i", music]
            cmd += ["-filter_complex",
                    f"[2:a]volume={music_volume},afade=t=out:st={max(0, tl.total - 1.5):.2f}:d=1.5[m];"
                    f"[1:a][m]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]",
                    "-map", "0:v", "-map", "[a]"]
        else:
            cmd += ["-map", "0:v", "-map", "1:a"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", f"{tl.total:.2f}",
                "-movflags", "+faststart", out_path]
        log(f"  rendering {tl.n} frames ({tl.total:.1f}s) at {W}x{H}...")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        if background:
            reader = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-stream_loop", "-1", "-i", background, "-vf",
                 f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={fps}",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
            for i in range(tl.n):
                raw = reader.stdout.read(W * H * 3)
                bg = Image.frombytes("RGB", (W, H), raw) if len(raw) == W * H * 3 else Image.new("RGB", (W, H))
                proc.stdin.write(fr.render(i, tl, bg_frame=bg).tobytes())
            reader.kill()
        else:
            workers = workers or max(1, min(8, (os.cpu_count() or 2)))
            if gl:
                workers = max(1, min(workers, (os.cpu_count() or 2) // 2))
            ctx = mp.get_context("fork") if hasattr(os, "fork") else None
            if ctx and workers > 1:
                with ctx.Pool(workers, initializer=_init_worker, initargs=({"fr": fr, "tl": tl},)) as pool:
                    for k, buf in enumerate(pool.imap(_work, range(tl.n), chunksize=4)):
                        proc.stdin.write(buf)
                        if k % (fps * 5) == 0:
                            log(f"    {k}/{tl.n}")
            else:
                for i in range(tl.n):
                    proc.stdin.write(fr.render(i, tl).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    return tl


class _Dummy:
    ppm = 1
    image = Image.new("RGB", (4, 4))


def _bg_renderer(plan, W, H, handle, attribution):
    return FrameRenderer(plan, _Dummy(), W, H, handle=handle, attribution=attribution, background=True)


def thumbnail(plan, out_path, fmt="horizontal", imagery="auto"):
    """A clickable top-down strategy thumbnail: whole hole, target line, big text."""
    W, H = (1280, 720) if fmt == "horizontal" else (1080, 1920)
    tex = make_texture(plan.hole, imagery, log=lambda *_: None)
    fr = FrameRenderer(plan, tex, W, H)
    hole = plan.hole
    L = hole.length_m
    mid = point_at(hole.path, L * 0.55)
    tx, ty = point_at(hole.path, L)
    yaw = math.atan2(ty - hole.tee.y, tx - hole.tee.x)
    height = L * (0.95 if W > H else 0.75)
    pitch = 62
    back = height / math.tan(math.radians(pitch)) * 0.95
    fr.cam.set(mid[0] - math.cos(yaw) * back, mid[1] - math.sin(yaw) * back, height, yaw, pitch)
    img = Image.new("RGB", (W, H))
    fr.ground(img)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    fr._polyline(d, fr.plan_pts, 14, (0, 0, 0, 110))
    fr._polyline(d, fr.plan_pts, 9, ACCENT + (255,))
    for aim in plan.aims:
        fr._ring(d, aim, 16, (255, 214, 0, 70), (255, 214, 0, 255), 5)
    fr._flag(d)
    big = font(int(min(W, H) * 0.16))
    small = font(int(min(W, H) * 0.065))
    x = int(W * 0.05)
    d.text((x, H * 0.12), f"HOLE {hole.number}", font=big, fill=(255, 255, 255), stroke_width=8,
           stroke_fill=(0, 0, 0))
    d.text((x, H * 0.12 + big.size * 1.1), "PLAY IT SMART", font=small, fill=ACCENT, stroke_width=6,
           stroke_fill=(0, 0, 0))
    img = img.convert("RGBA")
    img.alpha_composite(ov)
    img.convert("RGB").save(out_path, quality=92)
