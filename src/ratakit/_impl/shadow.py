"""Eclipse (shadow) geometry for solar radiation pressure and eclipse detection.

The Sun is a disc of radius ``R_sun``; the occulting body is an oblate spheroid with its polar
axis along z. The visible fraction of the solar disc follows the conical-shadow geometry of
Montenbruck and Gill, "Satellite Orbits", section 3.4.2, with the occulter's apparent radius
taken at its true limb: the tangent point of the spheroid's section by the plane through the
body centre, the satellite and the Sun. For a sphere this reduces to ``asin(R / r)``.

The array functions accept positions of shape ``(..., 3)``; the scalar wrappers are used in the
force model, where one state is evaluated at a time.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _limb_radius(
    r_sat: FloatArray, sun_dir: FloatArray, equatorial_radius_m: float, flattening: float
) -> FloatArray:
    """Vectorized apparent radius [rad] of the spheroid's limb seen from ``r_sat`` (..., 3)."""
    r = np.linalg.norm(r_sat, axis=-1)
    u = r_sat / r[..., None]
    w = sun_dir - np.sum(sun_dir * u, axis=-1)[..., None] * u
    w_norm = np.linalg.norm(w, axis=-1)
    aligned = w_norm < 1e-12 * np.linalg.norm(sun_dir, axis=-1)
    if np.any(aligned):
        # Sun on the satellite-centre axis: any plane through the axis will do.
        trial = np.where(
            (np.abs(u[..., 0]) < 0.9)[..., None],
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        )
        w_alt = trial - np.sum(trial * u, axis=-1)[..., None] * u
        w = np.where(aligned[..., None], w_alt, w)
        w_norm = np.linalg.norm(w, axis=-1)
    w = w / w_norm[..., None]
    a = equatorial_radius_m
    b = a * (1.0 - flattening)
    qa, qb = 1.0 / (a * a), 1.0 / (b * b)
    # Section of the spheroid by the plane spanned by (u, w): points p = x u + y w with
    # [x y] M [x y]^T = 1.
    m11 = qa * (u[..., 0] ** 2 + u[..., 1] ** 2) + qb * u[..., 2] ** 2
    m22 = qa * (w[..., 0] ** 2 + w[..., 1] ** 2) + qb * w[..., 2] ** 2
    m12 = qa * (u[..., 0] * w[..., 0] + u[..., 1] * w[..., 1]) + qb * u[..., 2] * w[..., 2]

    def quad(p: tuple[FloatArray, FloatArray], q: tuple[FloatArray, FloatArray]) -> FloatArray:
        out: FloatArray = m11 * p[0] * q[0] + m12 * (p[0] * q[1] + p[1] * q[0]) + m22 * p[1] * q[1]
        return out

    # Tangent points T from the observer O = (r, 0): O^T M T = 1 (polar line) and T^T M T = 1.
    scale = 1.0 / (r * (m11 * m11 + m12 * m12))
    p0 = (m11 * scale, m12 * scale)
    d = (-m12, m11)
    qa2 = quad(d, d)
    qb2 = quad(p0, d)
    qc2 = quad(p0, p0) - 1.0
    disc = np.sqrt(np.maximum(qb2 * qb2 - qa2 * qc2, 0.0))
    s1, s2 = (-qb2 + disc) / qa2, (-qb2 - disc) / qa2
    y1, y2 = p0[1] + s1 * d[1], p0[1] + s2 * d[1]
    # The tangent point on the Sun's side has the larger component along w.
    s = np.where(y1 >= y2, s1, s2)
    tx, ty = p0[0] + s * d[0], p0[1] + s * d[1]
    out: FloatArray = np.arctan2(np.abs(ty), r - tx)
    return out


def shadow_angles_array(
    r_sat: ArrayLike,
    r_sun: ArrayLike,
    equatorial_radius_m: float,
    sun_radius_m: float,
    flattening: float = 0.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the apparent radii and separation ``(a, b, c)`` [rad] for positions ``(..., 3)``.

    ``a`` is the apparent radius of the Sun, ``b`` the apparent radius of the occulter at its limb
    and ``c`` the angle between the centres of the two discs. The satellite is sunlit when
    ``c >= a + b`` and in umbra when ``c <= b - a``; ``c - (a + b)`` and ``c - (b - a)`` are
    smooth functions that vanish at the penumbra and umbra boundaries.

    Raises:
        ValueError: If a satellite position is inside the occulting body.
    """
    rs = np.asarray(r_sat, dtype=np.float64)
    sun = np.asarray(r_sun, dtype=np.float64)
    rs, sun = np.broadcast_arrays(rs, sun)
    sun_rel = sun - rs
    dist_sun = np.linalg.norm(sun_rel, axis=-1)
    dist_body = np.linalg.norm(rs, axis=-1)
    if np.any(dist_body <= equatorial_radius_m * (1.0 - flattening)):
        raise ValueError("satellite is inside the occulting body")
    a = np.arcsin(np.minimum(sun_radius_m / dist_sun, 1.0))
    b = _limb_radius(rs, sun, equatorial_radius_m, flattening)
    cos_c = -np.sum(rs * sun_rel, axis=-1) / (dist_body * dist_sun)
    c = np.arccos(np.clip(cos_c, -1.0, 1.0))
    return a, b, c


def limb_apparent_radius(
    r_sat: ArrayLike, sun_dir: ArrayLike, equatorial_radius_m: float, flattening: float
) -> float:
    """Return the angle [rad] between the body centre and its limb, seen from the satellite.

    The limb is taken in the plane containing the body centre, the satellite and the direction
    to the Sun, on the Sun's side.

    Args:
        r_sat: Satellite position in body-fixed axes [m] (outside the spheroid).
        sun_dir: Direction toward the Sun in the same axes (any positive length).
        equatorial_radius_m: Equatorial radius [m].
        flattening: Flattening of the spheroid (0 for a sphere).
    """
    rs = np.asarray(r_sat, dtype=np.float64)
    sd = np.asarray(sun_dir, dtype=np.float64)
    return float(_limb_radius(rs, sd, equatorial_radius_m, flattening))


def shadow_angles(
    r_sat: ArrayLike,
    r_sun: ArrayLike,
    equatorial_radius_m: float,
    sun_radius_m: float,
    flattening: float = 0.0,
) -> tuple[float, float, float]:
    """Scalar form of :func:`shadow_angles_array` for one position ``(3,)``."""
    a, b, c = shadow_angles_array(r_sat, r_sun, equatorial_radius_m, sun_radius_m, flattening)
    return float(a), float(b), float(c)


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
