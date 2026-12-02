"""Lat/lon <-> local metric coordinates (good enough at golf-course scale)."""
import math

M_PER_YD = 0.9144


def yd(meters: float) -> int:
    return int(round(meters / M_PER_YD))


def m(yards: float) -> float:
    return yards * M_PER_YD


class LocalProjection:
    """Equirectangular projection centered on a reference point. x = east, y = north (meters)."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self.kx = 111320.0 * math.cos(math.radians(lat0))
        self.ky = 110540.0

    def to_xy(self, lon: float, lat: float):
        return ((lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky)

    def to_lonlat(self, x: float, y: float):
        return (self.lon0 + x / self.kx, self.lat0 + y / self.ky)
