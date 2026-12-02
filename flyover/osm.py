"""Download a golf course's hole-by-hole layout from OpenStreetMap (free).

Uses the Overpass API, and falls back to the main OpenStreetMap API (bbox download) if Overpass is
busy or unreachable.

Output is a course JSON file (see courses/sample_links.json for the format). OpenStreetMap data is
(c) OpenStreetMap contributors, ODbL -- keep the on-screen credit the renderer adds.
"""
import json
import re
import time
import xml.etree.ElementTree as ET

import requests

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

FEATURE_TAGS = {
    ("golf", "tee"): "tee",
    ("golf", "fairway"): "fairway",
    ("golf", "green"): "green",
    ("golf", "bunker"): "bunker",
    ("golf", "water_hazard"): "water",
    ("golf", "lateral_water_hazard"): "water",
    ("natural", "water"): "water",
    ("water", "pond"): "water",
    ("water", "lake"): "water",
    ("golf", "rough"): "rough",
    ("natural", "wood"): "woods",
    ("landuse", "forest"): "woods",
    ("natural", "scrub"): "woods",
    ("golf", "out_of_bounds"): "oob",
    ("natural", "coastline"): "coastline",
    ("golf", "cartpath"): "cartpath",
    ("golf", "path"): "cartpath",
}


def _query(q: str) -> dict:
    last = None
    for attempt in range(2):
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        try:
            r = requests.post(url, data={"data": q}, timeout=60,
                              headers={"User-Agent": "flyover-studio/0.1"})
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Overpass query failed: {last}")


OSM_API = "https://api.openstreetmap.org/api/0.6/map"


def _osmapi_elements(bbox):
    """Raw bbox download from the main OSM API, converted to Overpass 'out geom' style elements."""
    s_, w_, n_, e_ = bbox
    r = requests.get(OSM_API, params={"bbox": f"{w_},{s_},{e_},{n_}"}, timeout=180,
                     headers={"User-Agent": "flyover-studio/0.1"})
    if r.status_code != 200:
        raise RuntimeError(f"OpenStreetMap API failed: HTTP {r.status_code} {r.text[:200]}")
    root = ET.fromstring(r.content)
    tags = lambda el: {t.get("k"): t.get("v") for t in el.findall("tag")}  # noqa: E731
    nodes, ways, out = {}, {}, []
    for n in root.findall("node"):
        lat, lon = float(n.get("lat")), float(n.get("lon"))
        nodes[n.get("id")] = {"lat": lat, "lon": lon}
        t = tags(n)
        if t:
            out.append({"type": "node", "lat": lat, "lon": lon, "tags": t})
    for w in root.findall("way"):
        geom = [nodes[nd.get("ref")] for nd in w.findall("nd") if nd.get("ref") in nodes]
        ways[w.get("id")] = geom
        out.append({"type": "way", "geometry": geom, "tags": tags(w)})
    for rel in root.findall("relation"):
        members = [{"role": m.get("role"), "geometry": ways[m.get("ref")]}
                   for m in rel.findall("member") if m.get("type") == "way" and m.get("ref") in ways]
        out.append({"type": "relation", "members": members, "tags": tags(rel)})
    return {"elements": out}


def find_course(name):
    """Locate a golf course by name. Returns (display_name, (south, west, north, east))."""
    r = requests.get("https://nominatim.openstreetmap.org/search",
                     params={"q": name, "format": "json", "limit": 10},
                     headers={"User-Agent": "flyover-studio/0.1"}, timeout=60)
    r.raise_for_status()
    hits = [h for h in r.json() if h.get("type") == "golf_course" or "golf" in h.get("display_name", "").lower()]
    if not hits:
        raise RuntimeError(f"No golf course called '{name}' found in OpenStreetMap. Try adding the city/state.")
    h = hits[0]
    lat, lon = float(h["lat"]), float(h["lon"])
    find_course.last_point = (lon, lat)
    s_, n_, w_, e_ = (float(v) for v in h["boundingbox"])
    pad = 0.002
    if (n_ - s_) < 0.006 or (e_ - w_) < 0.006:  # a building/point, not the whole course
        s_, n_, w_, e_ = lat - 0.011, lat + 0.011, lon - 0.014, lon + 0.014
        pad = 0
    return h["display_name"].split(",")[0], (s_ - pad, w_ - pad, n_ + pad, e_ + pad)


def fetch_course(name=None, bbox=None, _found=None, _point=None) -> dict:
    if not name and not bbox:
        raise ValueError("Give a course name or a bbox (south,west,north,east).")
    found_name = _found
    if not bbox:
        found_name, bbox = find_course(name)
        _point = find_course.last_point
    s_, w_, n_, e_ = bbox
    where = f"({s_},{w_},{n_},{e_})"
    q = f"""[out:json][timeout:90];
(
  way["golf"]{where};
  relation["golf"]{where};
  way["natural"~"^(water|wood|scrub|coastline)$"]{where};
  relation["natural"~"^(water|wood)$"]{where};
  way["landuse"="forest"]{where};
  node["natural"="tree"]{where};
  node["golf"="pin"]{where};
  way["leisure"="golf_course"]{where};
);
out geom;"""
    try:
        data = _query(q)
    except RuntimeError as e:
        print(f"  Overpass unavailable ({str(e)[:80]}...); using the OpenStreetMap API instead")
        data = _osmapi_elements(bbox)
    course_name, holes, features = found_name or name or "Golf Course", [], []
    boundaries = []  # (name, polygon ring) of every golf course in the box
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if tags.get("leisure") == "golf_course":
            ring = [[p["lon"], p["lat"]] for p in el.get("geometry", [])]
            if el["type"] == "relation":
                ring = [[p["lon"], p["lat"]] for m in el.get("members", []) if m.get("role") == "outer"
                        for p in m.get("geometry", [])]
            if len(ring) >= 4:
                boundaries.append((tags.get("name", ""), ring))
            continue
        if el["type"] == "node":
            if tags.get("natural") == "tree":
                features.append({"type": "tree", "coords": [[el["lon"], el["lat"]]]})
            elif tags.get("golf") == "pin":
                features.append({"type": "pin", "coords": [[el["lon"], el["lat"]]]})
            continue
        rings = []
        if el["type"] == "way" and "geometry" in el:
            rings = [[[p["lon"], p["lat"]] for p in el["geometry"]]]
        elif el["type"] == "relation":
            for mem in el.get("members", []):
                if mem.get("role", "outer") in ("outer", "") and "geometry" in mem:
                    rings.append([[p["lon"], p["lat"]] for p in mem["geometry"]])
        if not rings:
            continue
        if tags.get("golf") == "hole":
            try:
                number = int(re.sub(r"\D", "", tags.get("ref", "")) or 0)
            except ValueError:
                number = 0
            holes.append({
                "number": number,
                "par": int(tags["par"]) if str(tags.get("par", "")).isdigit() else None,
                "handicap": int(tags["handicap"]) if str(tags.get("handicap", "")).isdigit() else None,
                "name": tags.get("name"),
                "path": rings[0],
            })
            continue
        kind = None
        for (k, v), t in FEATURE_TAGS.items():
            if tags.get(k) == v:
                kind = t
                break
        if kind:
            for ring in rings:
                features.append({"type": kind, "coords": ring})
    _holes_on_course.chosen = None
    holes = _holes_on_course(holes, boundaries, name or found_name, _point)
    chosen = _holes_on_course.chosen
    if chosen is not None and _found is None:
        w0, s0, e0, n0 = chosen.bounds
        if s0 < bbox[0] or w0 < bbox[1] or n0 > bbox[2] or e0 > bbox[3]:
            pad = 0.002
            big = (min(s0, bbox[0]) - pad, min(w0, bbox[1]) - pad, max(n0, bbox[2]) + pad, max(e0, bbox[3]) + pad)
            print("  course extends past the search box; downloading the full course area...")
            return fetch_course(name, big, _found=found_name or name, _point=_point)
    if holes and boundaries and not name:
        course_name = holes[0].get("_course") or course_name
    for h in holes:
        h.pop("_course", None)
    holes.sort(key=lambda h: h["number"])
    if not holes:
        raise RuntimeError(
            "No golf=hole lines found. This course isn't mapped hole-by-hole in OpenStreetMap yet. "
            "Pick another course, or map it yourself at openstreetmap.org (free) and re-run.")
    return {"name": course_name, "bbox": list(bbox), "source": "OpenStreetMap", "attribution": "© OpenStreetMap contributors",
            "holes": holes, "features": features}


def _norm(s):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower())) - {"golf", "course", "club", "links", "the", "gc", "cc"}


def _holes_on_course(holes, boundaries, wanted, point=None):
    """Several courses often share one box (resorts!). Keep the holes inside the course that was asked for."""
    from shapely.geometry import LineString, Polygon
    if not boundaries:
        return holes
    polys = []
    for nm, ring in boundaries:
        try:
            polys.append((nm, Polygon(ring).buffer(0.0003)))
        except Exception:  # noqa: BLE001
            pass
    for h in holes:
        line = LineString(h["path"])
        h["_course"] = next((nm for nm, pg in polys if pg.contains(line.interpolate(0.5, normalized=True))), None)
    if wanted:
        w = _norm(wanted)
        scored = sorted({nm for nm, _ in polys if nm}, key=lambda nm: -len(w & _norm(nm)))
        if scored and w & _norm(scored[0]):
            best = scored[0]
            _holes_on_course.chosen = next(pg for nm, pg in polys if nm == best)
            return [h for h in holes if h["_course"] == best]
    if point:
        from shapely.geometry import Point
        pt = Point(point)
        near = min(polys, key=lambda p: p[1].distance(pt))
        if near[1].distance(pt) < 0.003:
            keep = [h for h in holes if h["_course"] == near[0]]
            if len(keep) >= 9:
                _holes_on_course.chosen = near[1]
                return keep
    # otherwise drop duplicates, keeping the first course that has each number
    seen, out = set(), []
    for h in holes:
        if h["number"] not in seen:
            seen.add(h["number"])
            out.append(h)
    return out


def save(course: dict, path: str):
    with open(path, "w") as f:
        json.dump(course, f, indent=1)
