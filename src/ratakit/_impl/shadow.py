"""Eclipse (shadow) function for solar radiation pressure.

Reference: Montenbruck and Gill, "Satellite Orbits", section 3.4.2 (conical shadow model).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike


def sunlight_fraction(
    r_sat: ArrayLike,
    r_sun: ArrayLike,
    occulter_radius_m: float,
    sun_radius_m: float,
) -> float:
    """Return the fraction of the solar disc visible from the satellite (0 umbra, 1 sunlit).

    The occulting body is a sphere of radius ``occulter_radius_m`` centred at the origin.
    Penumbra and the annular case (occulter smaller than the Sun) are included.

    Args:
        r_sat: Satellite position relative to the occulting body [m].
        r_sun: Sun position relative to the same origin [m].
        occulter_radius_m: Radius of the occulting body [m].
        sun_radius_m: Radius of the Sun [m].
    """
    rs = np.asarray(r_sat, dtype=np.float64)
    sun_rel = np.asarray(r_sun, dtype=np.float64) - rs
    dist_sun = float(np.linalg.norm(sun_rel))
    dist_body = float(np.linalg.norm(rs))
    if dist_body <= occulter_radius_m:
        return 0.0  # inside the occulting body
    a = math.asin(min(sun_radius_m / dist_sun, 1.0))  # apparent radius of the Sun
    b = math.asin(occulter_radius_m / dist_body)  # apparent radius of the occulter
    cos_c = float(-rs @ sun_rel) / (dist_body * dist_sun)
    c = math.acos(max(-1.0, min(1.0, cos_c)))  # angular separation of the two discs
    if c >= a + b:
        return 1.0
    if c <= b - a:
        return 0.0  # total eclipse
    if c <= a - b:
        return 1.0 - (b / a) ** 2  # annular eclipse
    x = (c * c + a * a - b * b) / (2.0 * c)
    y = math.sqrt(max(a * a - x * x, 0.0))
    area = (
        a * a * math.acos(max(-1.0, min(1.0, x / a)))
        + b * b * math.acos(max(-1.0, min(1.0, (c - x) / b)))
        - c * y
    )
    return 1.0 - area / (math.pi * a * a)
