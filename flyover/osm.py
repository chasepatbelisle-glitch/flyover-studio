"""Download a golf course's hole-by-hole layout from OpenStreetMap (free, via the Overpass API).

Output is a course JSON file (see courses/sample_links.json for the format). OpenStreetMap data is
(c) OpenStreetMap contributors, ODbL -- keep the on-screen credit the renderer adds.
"""
import json
import re
import time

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
    ("golf", "cartpath"): "cartpath",
    ("golf", "path"): "cartpath",
}


def _query(q: str) -> dict:
    last = None
    for attempt in range(4):
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        try:
            r = requests.post(url, data={"data": q}, timeout=180,
                              headers={"User-Agent": "flyover-studio/0.1"})
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Overpass query failed: {last}")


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
    s_, n_, w_, e_ = (float(v) for v in h["boundingbox"])
    pad = 0.002
    return h["display_name"].split(",")[0], (s_ - pad, w_ - pad, n_ + pad, e_ + pad)


def fetch_course(name=None, bbox=None) -> dict:
    if not name and not bbox:
        raise ValueError("Give a course name or a bbox (south,west,north,east).")
    found_name = None
    if not bbox:
        found_name, bbox = find_course(name)
    s_, w_, n_, e_ = bbox
    where = f"({s_},{w_},{n_},{e_})"
    q = f"""[out:json][timeout:90];
(
  way["golf"]{where};
  relation["golf"]{where};
  way["natural"~"^(water|wood|scrub)$"]{where};
  relation["natural"~"^(water|wood)$"]{where};
  way["landuse"="forest"]{where};
  node["natural"="tree"]{where};
  way["leisure"="golf_course"]{where};
);
out geom;"""
    data = _query(q)
    course_name, holes, features = found_name or name or "Golf Course", [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if tags.get("leisure") == "golf_course":
            if tags.get("name") and not found_name and not name:
                course_name = tags["name"]
            continue
        if el["type"] == "node" and tags.get("natural") == "tree":
            features.append({"type": "tree", "coords": [[el["lon"], el["lat"]]]})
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
    holes.sort(key=lambda h: h["number"])
    if not holes:
        raise RuntimeError(
            "No golf=hole lines found. This course isn't mapped hole-by-hole in OpenStreetMap yet. "
            "Pick another course, or map it yourself at openstreetmap.org (free) and re-run.")
    return {"name": course_name, "bbox": list(bbox), "source": "OpenStreetMap", "attribution": "© OpenStreetMap contributors",
            "holes": holes, "features": features}


def save(course: dict, path: str):
    with open(path, "w") as f:
        json.dump(course, f, indent=1)
