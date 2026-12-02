"""Generate courses/sample_links.json: a fictional 3-hole course in the same format the OSM fetcher
produces, so the whole pipeline can be tried offline."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from flyover.geo import LocalProjection  # noqa: E402

P = LocalProjection(36.5, -121.9)


def ll(pts):
    return [list(P.to_lonlat(x, y)) for x, y in pts]


def ellipse(cx, cy, rx, ry, rot=0.0, n=28, wobble=0.0, seed=1):
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        w = 1 + wobble * math.sin(3 * a + seed) * math.cos(2 * a + seed * 0.7)
        x, y = rx * math.cos(a) * w, ry * math.sin(a) * w
        c, s = math.cos(rot), math.sin(rot)
        out.append((cx + x * c - y * s, cy + x * s + y * c))
    out.append(out[0])
    return out


def ribbon(center, widths):
    """Polygon around a polyline with per-vertex half-widths."""
    left, right = [], []
    for i, (x, y) in enumerate(center):
        a = center[max(i - 1, 0)]
        b = center[min(i + 1, len(center) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy) or 1
        nx, ny = -dy / n, dx / n
        w = widths[i]
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    ring = left + right[::-1]
    ring.append(ring[0])
    return ring


holes, feats = [], []


def F(kind, pts):
    feats.append({"type": kind, "coords": ll(pts)})


# ---------------- Hole 1: par 4, dogleg right, bunkers right, water left of green
ox, oy = 0, 0
path = [(ox, oy), (ox + 10, oy + 230), (ox + 95, oy + 370)]
holes.append({"number": 1, "par": 4, "handicap": 5, "name": None, "path": ll(path)})
F("tee", ellipse(ox, oy - 4, 9, 14, 0.05))
fw_c = [(ox + 2, oy + 60), (ox + 6, oy + 150), (ox + 12, oy + 230), (ox + 45, oy + 290), (ox + 80, oy + 345)]
F("fairway", ribbon(fw_c, [13, 17, 19, 16, 12]))
F("green", ellipse(ox + 98, oy + 374, 16, 13, 0.6, wobble=0.12))
F("bunker", ellipse(ox + 30, oy + 218, 9, 15, 0.2, wobble=0.2, seed=2))
F("bunker", ellipse(ox + 33, oy + 248, 7, 9, 0.4, wobble=0.25, seed=3))
F("bunker", ellipse(ox + 112, oy + 356, 8, 5, -0.5, wobble=0.2, seed=4))
F("water", ellipse(ox + 60, oy + 395, 30, 18, 0.3, wobble=0.15, seed=5))
F("woods", ellipse(ox - 55, oy + 200, 25, 150, 0.0, wobble=0.1, seed=6))
F("woods", ellipse(ox + 95, oy + 170, 30, 90, 0.1, wobble=0.1, seed=7))

# ---------------- Hole 2: par 3 over water
ox, oy = 200, 380
path = [(ox, oy), (ox + 20, oy + 165)]
holes.append({"number": 2, "par": 3, "handicap": 15, "name": "The Pond", "path": ll(path)})
F("tee", ellipse(ox, oy - 4, 8, 12, 0.1))
F("green", ellipse(ox + 21, oy + 168, 17, 14, 0.2, wobble=0.12, seed=8))
F("water", ellipse(ox + 8, oy + 95, 45, 48, 0.0, wobble=0.15, seed=9))
F("bunker", ellipse(ox + 2, oy + 172, 6, 10, 0.3, wobble=0.2, seed=10))
F("bunker", ellipse(ox + 25, oy + 189, 10, 5, 0.1, wobble=0.2, seed=11))
F("woods", ellipse(ox + 75, oy + 110, 22, 90, 0.1, wobble=0.1, seed=12))

# ---------------- Hole 3: par 5, water crossing, bunkers left
ox, oy = 420, 300
path = [(ox, oy), (ox - 20, oy + 260), (ox - 70, oy + 500)]
holes.append({"number": 3, "par": 5, "handicap": 1, "name": None, "path": ll(path)})
F("tee", ellipse(ox, oy - 5, 9, 15, 0.0))
fw_c = [(ox - 5, oy + 80), (ox - 14, oy + 180), (ox - 20, oy + 250), (ox - 34, oy + 330), (ox - 52, oy + 420), (ox - 64, oy + 470)]
F("fairway", ribbon(fw_c, [14, 18, 17, 15, 16, 12]))
F("green", ellipse(ox - 72, oy + 505, 15, 18, 0.2, wobble=0.12, seed=13))
F("bunker", ellipse(ox - 40, oy + 215, 8, 18, 0.1, wobble=0.2, seed=14))
F("water", ribbon([(ox - 80, oy + 375), (ox - 30, oy + 372), (ox + 30, oy + 380)], [9, 10, 9]))
F("bunker", ellipse(ox - 92, oy + 498, 6, 12, 0.2, wobble=0.2, seed=15))
F("bunker", ellipse(ox - 55, oy + 522, 9, 5, 0.4, wobble=0.2, seed=16))
F("woods", ellipse(ox + 60, oy + 250, 25, 200, 0.05, wobble=0.1, seed=17))

course = {"name": "Sample Links", "source": "synthetic demo course",
          "attribution": "Demo course data", "holes": holes, "features": feats}
out = os.path.join(os.path.dirname(__file__), "..", "courses", "sample_links.json")
with open(out, "w") as f:
    json.dump(course, f, indent=1)
print("wrote", os.path.abspath(out))
