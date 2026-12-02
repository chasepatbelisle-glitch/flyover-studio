"""Load a course JSON and turn one hole into local-metric shapely geometry."""
import json
from dataclasses import dataclass, field

from shapely.geometry import LineString, Point, Polygon
from shapely.validation import make_valid

from .geo import LocalProjection, yd

HAZARD_TYPES = ("bunker", "water", "ocean", "woods", "oob")


@dataclass
class Feature:
    kind: str
    geom: object  # shapely geometry in local meters
    id: int = 0


@dataclass
class Hole:
    course_name: str
    number: int
    par: int
    path: LineString
    features: list = field(default_factory=list)
    attribution: str = "© OpenStreetMap contributors"
    handicap: int | None = None
    name: str | None = None
    proj: LocalProjection | None = None

    @property
    def length_m(self):
        return self.path.length

    @property
    def yards(self):
        return yd(self.path.length)

    @property
    def tee(self) -> Point:
        return Point(self.path.coords[0])

    @property
    def pin(self) -> Point:
        g = self.green
        if g is not None:
            pins = [f.geom for f in self.features if f.kind == "pin" and g.geom.buffer(3).contains(f.geom)]
            if pins:
                return pins[0]
            return g.geom.centroid
        return Point(self.path.coords[-1])

    @property
    def green(self):
        end = Point(self.path.coords[-1])
        greens = [f for f in self.features if f.kind == "green"]
        if not greens:
            return None
        best = min(greens, key=lambda f: f.geom.distance(end))
        return best if best.geom.distance(end) < 40 else None

    def of(self, *kinds):
        return [f for f in self.features if f.kind in kinds]


def _geom(kind, pts):
    if kind == "tree":
        return Point(pts[0]).buffer(5, quad_segs=4)
    if kind == "pin":
        return Point(pts[0])
    if len(pts) < 2:
        return None
    closed = len(pts) >= 4 and pts[0] == pts[-1]
    if kind == "cartpath":
        return LineString(pts).buffer(1.5)
    if kind == "coastline":
        return LineString(pts).buffer(-250, single_sided=True)
    if not closed:
        return None  # partial multipolygon ring; skip
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = make_valid(poly)
    return poly if not poly.is_empty else None


def load_course(path):
    with open(path) as f:
        return json.load(f)


def load_hole(course: dict, number: int, margin_m: float = 220) -> Hole:
    raw = next((h for h in course["holes"] if h["number"] == number), None)
    if raw is None:
        avail = ", ".join(str(h["number"]) for h in course["holes"])
        raise SystemExit(f"Hole {number} not found. Available: {avail}")
    lon0, lat0 = raw["path"][0]
    proj = LocalProjection(lat0, lon0)
    path = LineString([proj.to_xy(*p) for p in raw["path"]])
    area = path.buffer(margin_m)
    feats = []
    for i, fr in enumerate(course["features"]):
        pts = [proj.to_xy(*p) for p in fr["coords"]]
        if all(abs(x) > 5000 or abs(y) > 5000 for x, y in pts):
            continue
        g = _geom(fr["type"], pts)
        if g is None or not g.intersects(area):
            continue
        kind = {"tree": "woods", "coastline": "ocean"}.get(fr["type"], fr["type"])
        feats.append(Feature(kind, g, i))
    par = raw.get("par")
    if not par:
        y = yd(path.length)
        par = 3 if y <= 250 else 4 if y <= 480 else 5
    return Hole(course.get("name", "Golf Course"), number, par, path, feats,
                course.get("attribution", "© OpenStreetMap contributors"),
                raw.get("handicap"), raw.get("name"), proj)
