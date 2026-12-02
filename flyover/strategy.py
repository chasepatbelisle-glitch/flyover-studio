"""Course-management engine: measure hazards from the hole geometry, pick smart targets,
and write a narration script (which you can edit before rendering)."""
import math
import random
from dataclasses import dataclass, field

from shapely.geometry import Point

from .course import Hole
from .geo import m, yd

# How much we hate finding each hazard (penalty strokes-ish) and the clearance we want from it.
HAZARD_WEIGHT = {"water": 4.0, "ocean": 4.0, "oob": 4.0, "woods": 1.6, "bunker": 1.0}
HAZARD_CLEAR_M = {"water": 32, "ocean": 35, "oob": 32, "woods": 22, "bunker": 18}
NICE = {"water": "water", "ocean": "ocean", "oob": "out of bounds", "woods": "trees", "bunker": "bunker"}
NICE_PL = {"water": "water", "ocean": "ocean", "oob": "out of bounds", "woods": "trees", "bunker": "bunkers"}


@dataclass
class Player:
    driver_carry: int = 230   # yards
    fairway_wood: int = 205
    hybrid: int = 185
    wedge: int = 100


@dataclass
class HazardInfo:
    kind: str
    geom: object
    reach: int        # yards from tee to front edge
    carry: int        # yards from tee to far edge
    along: float      # meters along the hole to the hazard's nearest point
    side: str         # left / right / center
    lateral: float    # meters (negative = left)


@dataclass
class Segment:
    key: str
    text: str
    cam_from: float   # meters along the hole (negative = behind the tee)
    cam_to: float
    height: tuple = (55, 45)
    pitch: tuple = (30, 30)
    labels: list = field(default_factory=list)  # [{"text":..., "x":..., "y":...}]
    show_plan: bool = False


@dataclass
class Plan:
    hole: Hole
    hazards: list
    aims: list                # [(x, y)] tee -> ... -> pin shot targets (excluding tee & pin)
    aim_club: list            # descriptions
    segments: list
    title: str = ""


# --------------------------------------------------------------------------- geometry helpers

def tangent(path, d):
    d = max(0.0, min(path.length, d))
    a = path.interpolate(max(0.0, d - 5))
    b = path.interpolate(min(path.length, d + 5))
    dx, dy = b.x - a.x, b.y - a.y
    n = math.hypot(dx, dy) or 1.0
    return dx / n, dy / n


def point_at(path, d):
    """Point d meters along the path; extrapolates behind the tee / past the green."""
    if d < 0:
        tx, ty = tangent(path, 0)
        p = path.interpolate(0)
        return p.x + tx * d, p.y + ty * d
    if d > path.length:
        tx, ty = tangent(path, path.length)
        p = path.interpolate(path.length)
        e = d - path.length
        return p.x + tx * e, p.y + ty * e
    p = path.interpolate(d)
    return p.x, p.y


def lateral_of(path, pt):
    d = path.project(pt)
    tx, ty = tangent(path, d)
    c = path.interpolate(d)
    # right-hand normal = (ty, -tx); positive cross => left
    cross = tx * (pt.y - c.y) - ty * (pt.x - c.x)
    return d, -cross  # negative = left, positive = right


def side_word(lat, center_band=7):
    if abs(lat) < center_band:
        return "center"
    return "left" if lat < 0 else "right"


# --------------------------------------------------------------------------- analysis

def _coords(g):
    if hasattr(g, "geoms"):
        return [c for sub in g.geoms for c in _coords(sub)]
    if hasattr(g, "exterior"):
        return list(g.exterior.coords)
    return list(g.coords)


def analyze_hazards(hole: Hole, corridor_m=48):
    out = []
    tee = hole.tee
    green = hole.green
    for f in hole.of("bunker", "water", "ocean", "woods", "oob"):
        g = f.geom
        if g.is_empty or g.distance(hole.path) > corridor_m:
            continue
        coords = _coords(g) or [g.centroid.coords[0]]
        nearest_to_line = min((Point(c) for c in coords), key=lambda p: p.distance(hole.path))
        along, lat = lateral_of(hole.path, nearest_to_line)
        if f.kind != "woods" and g.intersects(hole.path.buffer(4)):
            lat = 0.0
        reach = yd(tee.distance(g))
        carry = yd(max(tee.distance(Point(c)) for c in coords))
        if f.kind == "ocean":
            cross = hole.path.intersection(g)
            pieces = [] if cross.is_empty else list(getattr(cross, "geoms", [cross]))
            spans = sorted((min(hole.path.project(Point(c)) for c in pc.coords),
                            max(hole.path.project(Point(c)) for c in pc.coords))
                           for pc in pieces if hasattr(pc, "coords") and len(pc.coords) > 1)
            if spans and spans[0][0] < m(120) and spans[0][1] > m(110):
                carry = yd(spans[0][1])
                lat = 0.0
            else:
                # side of the hole the sea lies on, sampled along the first 300 m
                votes = 0.0
                for d in range(30, int(min(hole.length_m, 300)), 30):
                    cx, cy = point_at(hole.path, d)
                    tx, ty = tangent(hole.path, d)
                    nx, ny = ty, -tx
                    r = g.distance(Point(cx + nx * 60, cy + ny * 60))
                    lft = g.distance(Point(cx - nx * 60, cy - ny * 60))
                    votes += lft - r
                lat = -40.0 if votes < 0 else 40.0
        out.append(HazardInfo(f.kind, g, reach, carry, along, side_word(lat), lat))
    out.sort(key=lambda h: h.along)
    return out


def _penalty(pt, hazards, green_geom=None):
    p = Point(pt)
    pen = 0.0
    for h in hazards:
        dist = h.geom.distance(p)
        clear = HAZARD_CLEAR_M[h.kind]
        if dist < clear:
            pen += HAZARD_WEIGHT[h.kind] * (clear - dist) / clear
    return pen


def choose_target(hole, hazards, max_carry_yd, along_start=0.0, min_carry_yd=None):
    """Best landing spot reachable from `along_start` with a club carrying <= max_carry_yd."""
    fairways = [f.geom for f in hole.of("fairway")]
    start = Point(point_at(hole.path, along_start))
    best, best_score = None, -1e9
    lo = min_carry_yd if min_carry_yd else max(max_carry_yd - 60, 60)
    for carry in range(int(max_carry_yd), int(lo) - 1, -5):
        # find the along-distance that is `carry` yards from start (straight line)
        d = along_start + m(carry)
        for _ in range(4):
            px, py = point_at(hole.path, d)
            err = m(carry) - start.distance(Point(px, py))
            d += err
        if d > hole.length_m - 25:
            continue
        tx, ty = tangent(hole.path, d)
        nx, ny = ty, -tx  # right normal
        cx, cy = point_at(hole.path, d)
        for lat in range(-27, 28, 3):
            pt = (cx + nx * lat, cy + ny * lat)
            p = Point(pt)
            if any(h.kind != "woods" and h.geom.distance(p) < 6 for h in hazards):
                continue  # never aim into (or right next to) a hazard
            score = 0.12 * d - 9.0 * _penalty(pt, hazards) - 0.08 * abs(lat)
            if fairways:
                inside = any(fw.contains(p) for fw in fairways)
                edge = min(fw.boundary.distance(p) for fw in fairways)
                score += (12 + min(edge, 12)) if inside else -14
            if score > best_score:
                best, best_score = (pt, carry, lat, d), score
    return best


def green_sides(hole, hazards, from_xy):
    """Which sides of the green are guarded, relative to the line from `from_xy` to the pin."""
    pin = hole.pin
    green = hole.green
    gx, gy = pin.x - from_xy[0], pin.y - from_xy[1]
    n = math.hypot(gx, gy) or 1
    fx, fy = gx / n, gy / n
    rx, ry = fy, -fx
    sides = {"short": [], "long": [], "left": [], "right": []}
    for h in hazards:
        ref = green.geom if green is not None else pin.buffer(15)
        if h.geom.distance(ref) > 20:
            continue
        c = h.geom.centroid
        if h.kind in ("ocean", "water", "woods") or h.geom.area > 3000:
            from shapely.ops import nearest_points
            c = nearest_points(h.geom, pin)[0]
        vx, vy = c.x - pin.x, c.y - pin.y
        a, r = vx * fx + vy * fy, vx * rx + vy * ry
        if abs(a) > abs(r):
            sides["long" if a > 0 else "short"].append(h)
        else:
            sides["right" if r > 0 else "left"].append(h)
    return sides


def _side_cost(lst):
    return sum(HAZARD_WEIGHT[h.kind] for h in lst)


def _list_words(items):
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def club_for(carry, player: Player):
    if carry >= player.driver_carry - 5:
        return "driver"
    if carry >= player.fairway_wood - 5:
        return "3-wood"
    if carry >= player.hybrid - 5:
        return "hybrid"
    return f"a club that carries about {carry}"


# --------------------------------------------------------------------------- script

def build_plan(hole: Hole, player: Player = Player(), seed=None) -> Plan:
    rnd = random.Random(seed if seed is not None else hole.number * 7919)
    hz = analyze_hazards(hole)
    L = hole.length_m
    pin = hole.pin
    pin_along = hole.path.project(pin)
    segs, aims, clubs = [], [], []

    hooks = [
        "Here's how to play it without making a big number.",
        "Here's the smart way to play it.",
        "Play it like a tour caddie would.",
        "One decision on the tee changes everything here.",
    ]
    hole_name = f" — {hole.name}" if hole.name else ""
    intro = (f"Hole {hole.number} at {hole.course_name}{hole_name}. "
             f"Par {hole.par}, {hole.yards} yards. {rnd.choice(hooks)}")
    segs.append(Segment("intro", intro, -110, -45, (142, 90), (24, 28)))

    tee_zone = [h for h in hz if h.kind == "ocean" and h.reach < player.driver_carry + 40] + [h for h in hz if h.kind != "ocean" and ( m(110) < h.along < m(player.driver_carry + 60) and h.kind != "woods"
                or (h.kind == "woods" and abs(h.lateral) < 30 and m(110) < h.along < m(player.driver_carry + 60)))]

    if hole.par == 3:
        sides = green_sides(hole, hz, (hole.tee.x, hole.tee.y))
        segs += _green_segments(hole, sides, (hole.tee.x, hole.tee.y), hole.yards, rnd,
                                cam_from=-45, intro_word="From the tee")
    else:
        # ---- tee shot hazards
        labels, phrases = [], []
        groups = {}
        oceans = [h for h in tee_zone if h.kind == "ocean"]
        if oceans:
            cross = [h for h in oceans if h.side == "center"]
            sides = sorted({h.side for h in oceans if h.side != "center"})
            bits = []
            if cross:
                bits.append(f"you have to carry the ocean, about {max(h.carry for h in cross)} yards")
            if sides:
                bits.append(f"the ocean runs all the way down the {' and '.join(sides)}")
            phrases.append(", and ".join(bits) if len(bits) < 2 else f"{bits[0]}, and {bits[1]}")
            big = max(oceans, key=lambda h: -h.reach)
            c = big.geom.boundary.interpolate(big.geom.boundary.project(hole.tee))
            labels.append({"text": f"Ocean  {max(h.carry for h in cross)} carry" if cross else "Ocean",
                           "x": c.x, "y": c.y})
        land = [h for h in tee_zone if h.kind != "ocean"]
        for h in land:
            groups.setdefault((h.kind, h.side), []).append(h)
        for (kind, side), lst in list(groups.items())[:4]:
            reach, carry = min(h.reach for h in lst), max(h.carry for h in lst)
            word = NICE_PL[kind] if len(lst) > 1 else NICE[kind]
            if kind == "woods" and side == "center":
                phrases.append(f"a tree sits in the middle of the fairway at {reach}")
                lab = f"Tree  {reach}"
            elif kind == "woods":
                phrases.append(f"trees tighten the {side} side")
                lab = f"Trees {side}"
            elif side == "center":
                phrases.append(f"{word} {'cross' if len(lst) > 1 else 'crosses'} the fairway at {reach}, "
                               f"{carry} to carry")
                lab = f"{NICE[kind].title()}  {reach} / {carry}"
            elif len(lst) > 1 and carry - reach > 40:
                phrases.append(f"{word} down the {side} from {reach} to {carry}")
                lab = f"{NICE_PL[kind].title()} {side}  {reach}–{carry}"
            else:
                phrases.append(f"{word} {side} at {reach}, {carry} to carry")
                lab = f"{NICE[kind].title()} {side}  {reach} / {carry}"
            big = max(lst, key=lambda h: h.geom.area)
            c = big.geom.representative_point()
            labels.append({"text": lab, "x": c.x, "y": c.y})
        first_hz = land[0].along if land else m(180)
        if phrases:
            t = "Off the tee: " + _list_words(phrases) + "."
        else:
            t = "Off the tee there's not much trouble, so this is a hole to be aggressive with your line."
        segs.append(Segment("tee", t, -45, max(first_hz - 110, 70), (90, 72), (28, 30), labels))

        # ---- target
        max_carry = player.driver_carry
        if hole.par == 4 and hole.yards < 340:
            max_carry = min(max_carry, hole.yards - player.wedge)  # leave a full wedge
        tgt = choose_target(hole, hz, max_carry)
        if tgt is None:
            tgt = (point_at(hole.path, m(max_carry)), max_carry, 0, m(max_carry))
        pt, carry, lat, along = tgt
        aims.append(pt)
        club = club_for(carry, player)
        clubs.append(club)
        aim_side = ("the middle" if abs(lat) < 5 else
                    f"the {'left' if lat < 0 else 'right'}{'-center' if abs(lat) < 14 else ' side'}")
        left = yd(Point(pt).distance(pin))
        why = ""
        danger = [h for h in tee_zone if h.reach <= player.driver_carry + 20 and h.kind != "woods"
                  and not (h.kind == "ocean" and h.side == "center")]
        if carry < player.driver_carry - 10 and danger:
            d0 = danger[0]
            why = f" Driver brings the {NICE[d0.kind]} into play. "
        elif danger:
            why = f" That keeps you away from the {NICE[danger[0].kind]}. "
            if danger[0].kind == "ocean":
                why = " That keeps you off the ocean side. "
        else:
            why = " "
        t = (f"The smart play: {club}"
             f"{'' if club.startswith('a club') else f', about {carry} yards'}, at {aim_side} of the fairway."
             f"{why}That leaves roughly {left} in.")
        segs.append(Segment("target", t.replace("  ", " "), segs[-1].cam_to, max(along - 150, segs[-1].cam_to + 30),
                            (72, 78), (30, 34),
                            [{"text": f"Target  {carry}", "x": pt[0], "y": pt[1]}], show_plan=True))
        from_xy, from_along, approach = pt, along, left

        # ---- par 5 second shot
        if hole.par >= 5 and left > player.fairway_wood + 20:
            lay = choose_target(hole, hz, min(left - player.wedge, player.fairway_wood), along_start=along,
                                min_carry_yd=80)
            if lay:
                lpt, lcarry, llat, lalong = lay
                aims.append(lpt)
                clubs.append(club_for(lcarry, player))
                rem = yd(Point(lpt).distance(pin))
                mid = [h for h in hz if along < h.along < hole.length_m - 40 and h.kind in ("water", "oob")]
                warn = ""
                if mid:
                    h0 = mid[0]
                    to_front = yd(Point(lpt).distance(h0.geom)) if h0.along > lalong else None
                    where = "crosses the fairway" if h0.side == "center" else f"sits {h0.side}"
                    warn = f"{NICE[h0.kind].title()} {where} up ahead, so this is a position shot. "
                    del to_front
                spot = {"left": "on the left side", "right": "on the right side"}.get(side_word(llat, 4), "in the middle of the fairway")
                if rem <= player.wedge + 30:
                    t = (f"Second shot: don't chase the green. {warn}Lay up to about {rem} yards, "
                         f"a full wedge you trust, and keep it {spot}.")
                else:
                    t = (f"Second shot: don't chase the green. {warn}Stay short of it and keep it on {spot} "
                         f"of the fairway. A longer third from {rem} beats a penalty drop.")
                segs.append(Segment("layup", t, segs[-1].cam_to, max(lalong - 140, segs[-1].cam_to + 30),
                                    (78, 75), (32, 34),
                                    [{"text": f"Lay-up  {rem} out", "x": lpt[0], "y": lpt[1]}], show_plan=True))
                from_xy, approach = lpt, rem
        sides = green_sides(hole, hz, from_xy)
        segs += _green_segments(hole, sides, from_xy, approach, rnd, cam_from=segs[-1].cam_to)

    outros = [
        "Play the percentages, not the hero shot. Follow for the next hole.",
        "Smart targets, fewer big numbers. Follow for more course strategy.",
        "Save this for your next round, and follow for the next hole.",
    ]
    segs.append(Segment("outro", rnd.choice(outros), segs[-1].cam_to, pin_along - 40, (90, 225), (40, 72),
                        show_plan=True))
    for s in segs:
        s.text = " ".join(s.text.split())
    title = f"How to play Hole {hole.number} at {hole.course_name} (Par {hole.par}, {hole.yards} yds)"
    return Plan(hole, hz, aims, clubs, segs, title)


def _green_segments(hole, sides, from_xy, dist_yd, rnd, cam_from, intro_word="Into the green"):
    pin_along = hole.path.project(hole.pin)
    labels, guards = [], []
    for side, lst in sides.items():
        kinds = sorted({h.kind for h in lst}, key=lambda k: -HAZARD_WEIGHT[k])
        if kinds:
            guards.append(f"{_list_words([NICE_PL[k] if len(lst) > 1 and k == 'bunker' else NICE[k] for k in kinds])} {side}")
        for h in lst:
            c = h.geom.representative_point()
            labels.append({"text": f"{NICE[h.kind].title()} {side}", "x": c.x, "y": c.y})
    costs = {s: _side_cost(l) for s, l in sides.items()}
    safe = min(costs, key=lambda s: (costs[s], {"short": 0, "right": 1, "left": 1, "long": 2}[s]))
    worst = max(costs, key=costs.get)
    if not guards:
        t = (f"{intro_word}, {dist_yd} yards to an open green. Nothing guards it, "
             f"so fire at the flag and make your best swing.")
    else:
        t = f"{intro_word}, {dist_yd} yards. The green has {_list_words(guards)}. "
        if costs[worst] >= 3:
            t += f"Missing {worst} is the big number, so take it out of play. "
        if costs[safe] == 0:
            t += {"short": "Short is your bail-out: play to the front half and a miss still leaves an easy chip.",
                  "long": "Long is the safe miss, so take the extra club.",
                  "left": "Your bail-out is left: favor the left half of the green.",
                  "right": "Your bail-out is right: favor the right half of the green."}[safe]
        else:
            t += "Aim for the fat part of the green and be happy with any putt."
    pin = hole.pin
    seen, uniq = set(), []
    for lab in sorted(labels, key=lambda l: Point(l["x"], l["y"]).distance(pin)):
        if lab["text"] not in seen:
            seen.add(lab["text"])
            uniq.append(lab)
    labels = uniq[:3]
    labels.append({"text": f"Pin  {dist_yd}", "x": pin.x, "y": pin.y})
    return [Segment("approach", t, cam_from, max(pin_along - 120, cam_from + 20), (75, 67), (32, 36), labels,
                    show_plan=True)]


# --------------------------------------------------------------------------- script file I/O

def plan_to_dict(plan: Plan):
    return {
        "title": plan.title,
        "note": "Edit any 'text' below, then re-run build with --script pointing at this file.",
        "segments": [{"key": s.key, "text": s.text} for s in plan.segments],
    }


def apply_script(plan: Plan, data: dict):
    by_key = {s["key"]: s["text"] for s in data.get("segments", [])}
    for s in plan.segments:
        if s.key in by_key and by_key[s.key]:
            s.text = " ".join(str(by_key[s.key]).split())
    if data.get("title"):
        plan.title = data["title"]
    return plan
