"""Procedurally generated sound design: ocean, wind, birds, swooshes, club strike, landing.

Everything is synthesized from noise and sine waves in code, so there are no sound libraries to
license and nothing to attribute.
"""
import numpy as np

from .voice import RATE


def _band(x, lo, hi, rate=RATE):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / rate)
    soft = np.clip((f - lo * 0.8) / (lo * 0.2 + 1e-9), 0, 1) * np.clip((hi * 1.2 - f) / (hi * 0.2), 0, 1)
    return np.fft.irfft(X * soft, n=len(x))


def _norm(x, peak=1.0):
    m = np.max(np.abs(x)) or 1.0
    return x / m * peak


def ocean(seconds, rng):
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    rumble = _norm(_band(rng.standard_normal(n), 40, 400))
    wash = _norm(_band(rng.standard_normal(n), 500, 4000))
    # waves arrive every ~6-9 s: slow swell + a foamy crash on each crest
    period = rng.uniform(6.5, 8.5)
    phase = (t / period + rng.uniform(0, 1)) % 1.0
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * t / period) ** 2
    crash = np.exp(-((phase - 0.15) ** 2) / 0.012) + 0.4 * np.exp(-((phase - 0.35) ** 2) / 0.05)
    return _norm(rumble * swell * 0.8 + wash * (0.15 + 0.85 * crash) * 0.6)


def wind(seconds, rng):
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    base = _norm(_band(rng.standard_normal(n), 120, 900))
    gust = 0.5 + 0.5 * np.sin(2 * np.pi * t / rng.uniform(5, 9) + rng.uniform(0, 6)) ** 2
    return _norm(base * gust)


def birds(seconds, rng):
    n = int(seconds * RATE)
    out = np.zeros(n)
    t0 = rng.uniform(1.0, 3.0)
    while t0 < seconds - 1:
        f0 = rng.uniform(2600, 4200)
        for k in range(int(rng.integers(2, 5))):
            d = rng.uniform(0.06, 0.13)
            m = int(d * RATE)
            tt = np.arange(m) / RATE
            sweep = f0 * (1 + rng.uniform(0.15, 0.45) * np.sin(np.pi * tt / d))
            chirp = np.sin(2 * np.pi * np.cumsum(sweep) / RATE) * np.sin(np.pi * tt / d) ** 2
            i0 = int((t0 + k * rng.uniform(0.12, 0.2)) * RATE)
            out[i0:i0 + m] += chirp[: max(0, min(m, n - i0))]
        t0 += rng.uniform(3.0, 8.0)
    return out


def whoosh(rng, dur=0.9):
    n = int(dur * RATE)
    t = np.linspace(0, 1, n)
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    for lo, hi, c in ((200, 700, 0.3), (600, 1800, 0.5), (1500, 4500, 0.65)):
        out += _band(noise, lo, hi) * np.exp(-((t - c) ** 2) / 0.03)
    return _norm(out)


def strike(rng):
    n = int(0.25 * RATE)
    t = np.arange(n) / RATE
    click = rng.standard_normal(n) * np.exp(-t / 0.004)
    ring = np.sin(2 * np.pi * 2100 * t) * np.exp(-t / 0.03) * 0.5
    return _norm(_band(click, 800, 8000) + ring)


def swish(rng):
    """Ball leaving: short airy sweep."""
    n = int(0.6 * RATE)
    t = np.linspace(0, 1, n)
    return _norm(_band(rng.standard_normal(n), 1500, 6000) * np.exp(-((t - 0.25) ** 2) / 0.02))


def thud(rng):
    n = int(0.3 * RATE)
    t = np.arange(n) / RATE
    return _norm(_band(rng.standard_normal(n), 60, 500) * np.exp(-t / 0.05))


def _db(x, db):
    return x * (10 ** (db / 20)) * 32767


def soundscape(total_s, shots, ambience="links", seed=7):
    """Full-length bed + effects. shots: [(start_s, flight_s)]. Returns float32 samples (int16 scale)."""
    rng = np.random.default_rng(seed)
    n = int(total_s * RATE) + RATE
    bed = np.zeros(n)
    if ambience == "ocean":
        bed += _db(ocean(n / RATE, rng), -24)
        bed += _db(_norm(birds(n / RATE, rng)), -36)
    else:
        bed += _db(wind(n / RATE, rng), -30)
        bed += _db(_norm(birds(n / RATE, rng)), -30)
    fade = int(1.0 * RATE)
    bed[:fade] *= np.linspace(0, 1, fade)
    bed[-fade:] *= np.linspace(1, 0, fade)

    def put(sig, at, db):
        i0 = int(at * RATE)
        seg = _db(sig, db)[: max(0, n - i0)]
        bed[i0:i0 + len(seg)] += seg

    put(whoosh(rng), 0.15, -14)
    for start, flight in shots:
        put(strike(rng), start, -12)
        put(swish(rng), start + 0.02, -20)
        put(thud(rng), start + flight, -18)
    return bed.astype(np.float32)
