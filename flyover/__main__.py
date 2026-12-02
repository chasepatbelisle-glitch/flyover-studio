"""Flyover Studio command line.

  python -m flyover fetch "Bethpage Black"            # real course from OpenStreetMap -> courses/*.json
  python -m flyover holes courses/bethpage_black.json  # what's mapped
  python -m flyover plan  courses/bethpage_black.json --hole 4      # write an editable script
  python -m flyover build courses/bethpage_black.json --hole 4      # render the video
  python -m flyover build courses/bethpage_black.json --hole all --format vertical horizontal
"""
import argparse
import os
import re
import sys

import yaml

from . import osm
from .course import load_course, load_hole
from .posting import posting_copy
from .strategy import Player, apply_script, build_plan, plan_to_dict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def cmd_fetch(a):
    bbox = tuple(float(v) for v in a.bbox.split(",")) if a.bbox else None
    print("Downloading course layout from OpenStreetMap...")
    course = osm.fetch_course(name=a.name, bbox=bbox)
    out = a.out or os.path.join(ROOT, "courses", slug(course["name"]) + ".json")
    osm.save(course, out)
    print(f"Saved {course['name']}: {len(course['holes'])} holes, {len(course['features'])} features -> {out}")
    _print_holes(course)


def _print_holes(course):
    for h in course["holes"]:
        print(f"  hole {h['number']:>2}  par {h.get('par') or '?'}")


def cmd_holes(a):
    c = load_course(a.course)
    print(c["name"])
    _print_holes(c)


def _holes(course, spec):
    if spec == "all":
        return [h["number"] for h in course["holes"]]
    return [int(x) for x in str(spec).split(",")]


def _plan(course, n, a):
    hole = load_hole(course, n)
    if not hole.of("bunker", "water"):
        print(f"  ! Hole {n}: no bunkers or water are mapped in OpenStreetMap, so the tips can't see the hazards."
              f" Check/edit the script before posting.")
    if hole.green is None:
        print(f"  ! Hole {n}: no green outline mapped; using the end of the hole line as the pin.")
    plan = build_plan(hole, Player(driver_carry=a.driver))
    script = a.script or _script_path(course, n)
    if os.path.exists(script):
        with open(script) as f:
            apply_script(plan, yaml.safe_load(f) or {})
        print(f"  using script {script}")
    return plan


def _script_path(course, n):
    return os.path.join(ROOT, "scripts", f"{slug(course['name'])}_h{n}.yaml")


def cmd_plan(a):
    course = load_course(a.course)
    for n in _holes(course, a.hole):
        plan = build_plan(load_hole(course, n), Player(driver_carry=a.driver))
        path = _script_path(course, n)
        if os.path.exists(path) and not a.force:
            print(f"{path} exists (use --force to regenerate)")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(plan_to_dict(plan), f, sort_keys=False, width=100, allow_unicode=True)
        print(f"\n{plan.title}\n  -> {path}")
        for s in plan.segments:
            print(f"  [{s.key}] {s.text}")


def cmd_build(a):
    from . import voice as voicemod
    from .render import render_video, thumbnail

    course = load_course(a.course)
    voice = voicemod.Voice(model=a.voice, engine=a.engine, speed=a.speed)
    outdir = a.out or os.path.join(ROOT, "out", slug(course["name"]))
    os.makedirs(outdir, exist_ok=True)
    if course.get("source") == "synthetic demo course" and a.imagery == "auto":
        a.imagery = "painted"  # fictional course: don't drape it over a real photo
    for n in _holes(course, a.hole):
        plan = _plan(course, n, a)
        print(f"\n{plan.title}")
        base = os.path.join(outdir, f"hole{n:02d}")
        for fmt in a.format:
            path = f"{base}_{fmt}.mp4"
            render_video(plan, path, fmt=fmt, fps=a.fps, voice=voice, music=a.music, handle=a.handle,
                         background=a.background, imagery=a.imagery, scale=a.scale,
                         sfx=not a.no_sfx, terrain=a.terrain)
            print(f"  ✓ {path}")
        thumbnail(plan, f"{base}_thumb.jpg", imagery=a.imagery)
        with open(f"{base}_post.txt", "w") as f:
            f.write(posting_copy(plan, a.handle))
        print(f"  ✓ {base}_thumb.jpg, {base}_post.txt")


def cmd_make(a):
    """Course name + hole(s) -> finished videos. Fetches and plans only when needed."""
    path = os.path.join(ROOT, "courses", slug(a.name) + ".json")
    if not os.path.exists(path):
        hits = [f for f in os.listdir(os.path.join(ROOT, "courses")) if f.startswith(slug(a.name)[:12])]
        if hits:
            path = os.path.join(ROOT, "courses", hits[0])
        else:
            print("Downloading course layout from OpenStreetMap...")
            course = osm.fetch_course(name=a.name)
            path = os.path.join(ROOT, "courses", slug(course["name"]) + ".json")
            osm.save(course, path)
            print(f"Saved {course['name']}: {len(course['holes'])} holes -> {path}")
    a.course = path
    a.force = False
    cmd_plan(a)
    if a.review:
        print("\nReview/edit the script(s) above, then run the same command without --review to render.")
        return
    cmd_build(a)


def main(argv=None):
    p = argparse.ArgumentParser(prog="flyover", description="Free golf flyover + course-management videos")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download a real course from OpenStreetMap")
    f.add_argument("name", nargs="?", help='course name, e.g. "Pinehurst No. 2" (add a town if ambiguous)')
    f.add_argument("--bbox", help="south,west,north,east instead of a name")
    f.add_argument("--out")
    f.set_defaults(fn=cmd_fetch)

    h = sub.add_parser("holes", help="list holes in a course file")
    h.add_argument("course")
    h.set_defaults(fn=cmd_holes)

    for name, fn in (("plan", cmd_plan), ("build", cmd_build), ("make", cmd_make)):
        s = sub.add_parser(name, help={"make": "course name + hole -> finished video (fetch, plan, build)"}.get(name))
        if name == "make":
            s.add_argument("name", help='e.g. "Pebble Beach Golf Links"')
            s.add_argument("--review", action="store_true", help="stop after writing the script so you can edit it")
        else:
            s.add_argument("course")
        s.add_argument("--hole", default="1", help="number, list (1,2,3) or 'all'")
        s.add_argument("--driver", type=int, default=230, help="your audience's driver carry in yards")
        s.set_defaults(fn=fn)
        if name == "plan":
            s.add_argument("--force", action="store_true")
        if name != "plan":
            s.add_argument("--format", nargs="+", default=["vertical"], choices=["vertical", "horizontal", "square"])
            s.add_argument("--imagery", default="auto", choices=["auto", "usgs", "painted"],
                           help="auto = real USGS aerial photo (US courses), else painted map")
            s.add_argument("--script", help="edited script YAML (default: scripts/<course>_h<N>.yaml if present)")
            s.add_argument("--voice", help="Piper voice .onnx (default: first file in ./voices)")
            s.add_argument("--engine", default="auto", choices=["auto", "piper", "espeak", "silent"])
            s.add_argument("--speed", type=float, default=1.05)
            s.add_argument("--music", help="royalty-free music file to mix under the voice")
            s.add_argument("--background", help="use your own footage (e.g. a Google Earth Studio render)")
            s.add_argument("--handle", default="", help="your @handle, shown on screen")
            s.add_argument("--fps", type=int, default=30)
            s.add_argument("--terrain", default="auto", choices=["auto", "on", "off"],
                           help="3D terrain + trees from real elevation (auto = when aerial photo is used)")
            s.add_argument("--no-sfx", action="store_true", help="turn off ambience and shot sounds")
            s.add_argument("--scale", type=float, default=1.0, help="0.5 = fast half-res preview")
            s.add_argument("--out")

    a = p.parse_args(argv)
    if a.cmd == "fetch" and not a.name and not a.bbox:
        p.error("fetch needs a course name or --bbox")
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
