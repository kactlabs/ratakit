"""Eclipse (shadow) function for solar radiation pressure.

The Sun is a disc of radius ``R_sun``; the occulting body is an oblate spheroid. The visible
fraction of the solar disc follows the conical-shadow geometry of Montenbruck and Gill,
"Satellite Orbits", section 3.4.2, with the occulter's apparent radius taken at its true limb:
the tangent point of the spheroid's section by the plane through the body centre, the
satellite and the Sun. For a sphere this reduces to ``asin(R / r)``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def limb_apparent_radius(
    r_sat: FloatArray, sun_dir: FloatArray, equatorial_radius_m: float, flattening: float
) -> float:
    """Return the angle [rad] between the body centre and its limb, seen from the satellite.

    The limb is taken in the plane containing the body centre, the satellite and the direction
    to the Sun, on the Sun's side. For a spheroid with the polar axis along z, the section of
    that plane is an ellipse; its tangent point from the satellite gives the limb.

    Args:
        r_sat: Satellite position in body-fixed axes [m] (outside the spheroid).
        sun_dir: Direction toward the Sun in the same axes (any positive length).
        equatorial_radius_m: Equatorial radius [m].
        flattening: Flattening of the spheroid (0 for a sphere).
    """
    r = float(np.linalg.norm(r_sat))
    u = r_sat / r
    w = sun_dir - (sun_dir @ u) * u
    w_norm = float(np.linalg.norm(w))
    if w_norm < 1e-12 * float(np.linalg.norm(sun_dir)):
        # Sun on the satellite-centre axis: any plane through the axis will do.
        trial = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        w = trial - (trial @ u) * u
        w_norm = float(np.linalg.norm(w))
    w = w / w_norm
    a = equatorial_radius_m
    b = a * (1.0 - flattening)
    qa, qb = 1.0 / (a * a), 1.0 / (b * b)
    # Section of the spheroid by the plane spanned by (u, w): points p = x u + y w with
    # p^T M p = 1, where M is the spheroid's quadratic form restricted to the plane.
    m11 = qa * (u[0] * u[0] + u[1] * u[1]) + qb * u[2] * u[2]
    m22 = qa * (w[0] * w[0] + w[1] * w[1]) + qb * w[2] * w[2]
    m12 = qa * (u[0] * w[0] + u[1] * w[1]) + qb * u[2] * w[2]
    # Tangent points T from the observer O = (r, 0): O^T M T = 1 (polar line) and T^T M T = 1.
    n = np.array([m11, m12])
    p0 = n / (r * float(n @ n))
    d = np.array([-m12, m11])
    mat = np.array([[m11, m12], [m12, m22]])
    qa2 = float(d @ mat @ d)
    qb2 = float(p0 @ mat @ d)
    qc2 = float(p0 @ mat @ p0) - 1.0
    disc = math.sqrt(max(qb2 * qb2 - qa2 * qc2, 0.0))
    roots = ((-qb2 + disc) / qa2, (-qb2 - disc) / qa2)
    tangents = [p0 + s * d for s in roots]
    # The tangent point on the Sun's side has the larger component along w (y > 0).
    t = max(tangents, key=lambda point: float(point[1]))
    return math.atan2(abs(float(t[1])), r - float(t[0]))


def shadow_angles(
    r_sat: ArrayLike,
    r_sun: ArrayLike,
    equatorial_radius_m: float,
    sun_radius_m: float,
    flattening: float = 0.0,
) -> tuple[float, float, float]:
    """Return the apparent radii and separation ``(a, b, c)`` [rad] of the Sun and the occulter.

    ``a`` is the apparent radius of the Sun, ``b`` the apparent radius of the occulter at its limb
    and ``c`` the angle between the centres of the two discs. The satellite is sunlit when
    ``c >= a + b`` and in umbra when ``c <= b - a``; ``c - (a + b)`` and ``c - (b - a)`` are
    smooth functions that vanish at the penumbra and umbra boundaries.

    Raises:
        ValueError: If the satellite is inside the occulting body.
    """
    rs = np.asarray(r_sat, dtype=np.float64)
    sun_rel = np.asarray(r_sun, dtype=np.float64) - rs
    dist_sun = float(np.linalg.norm(sun_rel))
    dist_body = float(np.linalg.norm(rs))
    if dist_body <= equatorial_radius_m * (1.0 - flattening):
        raise ValueError("satellite is inside the occulting body")
    a = math.asin(min(sun_radius_m / dist_sun, 1.0))
    b = limb_apparent_radius(rs, sun_rel + rs, equatorial_radius_m, flattening)
    cos_c = float(-rs @ sun_rel) / (dist_body * dist_sun)
    c = math.acos(max(-1.0, min(1.0, cos_c)))
    return a, b, c


def sunlight_fraction(
    r_sat: ArrayLike,
    r_sun: ArrayLike,
    equatorial_radius_m: float,
    sun_radius_m: float,
    flattening: float = 0.0,
) -> float:
    """Return the fraction of the solar disc visible from the satellite (0 umbra, 1 sunlit).

    Handles umbra, penumbra and the annular case (occulter apparent size smaller than the Sun).

    Args:
        r_sat: Satellite position relative to the occulting body, in body-fixed axes [m].
        r_sun: Sun position relative to the occulting body, in the same axes [m].
        equatorial_radius_m: Equatorial radius of the occulting body [m].
        sun_radius_m: Radius of the Sun [m].
        flattening: Flattening of the occulting body (default 0, a sphere). The polar axis is z.
    """
    try:
        a, b, c = shadow_angles(r_sat, r_sun, equatorial_radius_m, sun_radius_m, flattening)
    except ValueError:
        return 0.0  # inside the occulting body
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
