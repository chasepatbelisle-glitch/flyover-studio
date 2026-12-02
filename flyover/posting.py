"""Ready-to-paste titles, captions and hashtags for each platform."""

BASE_TAGS = ["golf", "golftips", "coursemanagement", "golfstrategy", "golfcourse", "golfswing", "golflife"]


def _slug(s):
    return "".join(ch for ch in s.title() if ch.isalnum())


def posting_copy(plan, handle=""):
    h = plan.hole
    tip = next((s.text for s in plan.segments if s.key in ("target", "approach")), "")
    course_tag = _slug(h.course_name)
    tags = BASE_TAGS + [course_tag.lower()]
    hashtags = " ".join("#" + t for t in tags)
    credit = f"Map data: {h.attribution}." if h.attribution else ""
    hook = f"Hole {h.number} at {h.course_name}: par {h.par}, {h.yards} yards. Here's the smart way to play it."
    lines = [
        "=== YOUTUBE SHORTS ===",
        f"Title: {plan.title} #shorts"[:100],
        "Description:",
        hook,
        tip,
        "",
        "Which hole should I break down next? Comment the course + hole number.",
        credit,
        hashtags + " #shorts",
        "",
        "=== TIKTOK ===",
        f"{hook} {tip.split('. ')[-1] if len(tip) > 150 else tip} Which course next? 👇 {' '.join('#' + t for t in tags[:5])}",
        "",
        "=== INSTAGRAM REELS ===",
        hook,
        "",
        tip,
        "",
        "💾 Save this for your next round. Comment the course you want broken down next.",
        credit,
        "",
        hashtags,
        "",
        "=== FACEBOOK REELS ===",
        f"{hook} {tip} Which hole at {h.course_name} gives you the most trouble?",
        credit,
    ]
    if handle:
        lines += ["", f"(Channel: {handle})"]
    return "\n".join(lines) + "\n"
