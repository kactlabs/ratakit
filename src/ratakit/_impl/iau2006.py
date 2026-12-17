"""IAU 2006/2000A CIO-based celestial-to-terrestrial transformation kernels.

References: IERS Conventions (2010) chapter 5 (eqs. 5.10-5.16, 5.15 for ERA, tables 5.2a,
5.2b, 5.2d, 5.2e) and Capitaine & Wallace (2006). Time arguments ``t`` are Julian centuries
of TT since J2000.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit._impl.nutation_2000a import SeriesBlock, cip_series
from ratakit._impl.rotations import (
    ARCSEC_TO_RAD,
    SECONDS_PER_JULIAN_CENTURY,
    TWO_PI,
    drz,
    rx,
    ry,
    rz,
)

FloatArray = NDArray[np.float64]
_UAS_TO_RAD = 1e-6 * ARCSEC_TO_RAD
_CHUNK = 1024
#: Grid spacing [Julian centuries] used to accelerate long epoch arrays (a quarter day).
_GRID_STEP = 0.25 / 36525.0
_GRID_MIN_EPOCHS = 256

# Delaunay arguments (IERS 2003), arcseconds as polynomials in t (ascending powers).
_DELAUNAY_ARCSEC = (
    (485868.249036, 1717915923.2178, 31.8792, 0.051635, -0.00024470),  # l
    (1287104.793048, 129596581.0481, -0.5532, 0.000136, -0.00001149),  # l'
    (335779.526232, 1739527262.8478, -12.7512, -0.001037, 0.00000417),  # F
    (1072260.703692, 1602961601.2090, -6.3706, 0.006593, -0.00003169),  # D
    (450160.398036, -6962890.5431, 7.4722, 0.007702, -0.00005939),  # Omega
)
# Planetary mean longitudes (IERS 2010 table 5.2e), radians: (constant, rate per century).
_PLANETARY = (
    (4.402608842, 2608.7903141574),  # Mercury
    (3.176146697, 1021.3285546211),  # Venus
    (1.753470314, 628.3075849991),  # Earth
    (6.203480913, 334.0612426700),  # Mars
    (0.599546497, 52.9690962641),  # Jupiter
    (0.874016757, 21.3299104960),  # Saturn
    (5.481293872, 7.4781598567),  # Uranus
    (5.311886287, 3.8133035638),  # Neptune
)
_PRECESSION_PA = (0.0, 0.02438175, 0.00000538691)  # general precession in longitude [rad]

# Polynomial parts of X, Y and s + XY/2, microarcseconds (IERS 2010 eq. 5.16).
_POLY_X = (-16617.0, 2004191898.0, -429782.9, -198618.34, 7.578, 5.9285)
_POLY_Y = (-6951.0, -25896.0, -22407274.7, 1900.59, 1112.526, 0.1358)
_POLY_S = (94.0, 3808.65, -122.68, -72574.11, 27.98, 15.62)

#: IAU 2006 value of the TIO locator rate: s' = -47 microarcseconds per century.
_SPRIME_RATE_ARCSEC = -47e-6
#: Earth rotation angle: 2*pi*(0.7790572732640 + 1.00273781191135448 * Tu).
_ERA_OFFSET = 0.7790572732640
_ERA_RATE_PER_DAY = 0.00273781191135448
#: d(ERA)/d(UT1 second) [rad/s].
ERA_RATE_RAD_PER_UT1_S = TWO_PI * (1.0 + _ERA_RATE_PER_DAY) / 86400.0


def _poly(coeffs: tuple[float, ...], t: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Evaluate a polynomial and its derivative at ``t``."""
    value = np.zeros_like(t)
    deriv = np.zeros_like(t)
    for k, c in enumerate(coeffs):
        value = value + c * t**k
        if k:
            deriv = deriv + k * c * t ** (k - 1)
    return value, deriv


def fundamental_arguments(t: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Return the 14 fundamental arguments and their rates.

    Order: l, l', F, D, Omega, L_Me, L_Ve, L_E, L_Ma, L_Ju, L_Sa, L_Ur, L_Ne, p_A.

    Args:
        t: TT Julian centuries since J2000, shape ``(N,)``.

    Returns:
        ``(args, rates)`` with shapes ``(N, 14)``; angles in radians (reduced to
        ``[0, 2*pi)`` except p_A) and rates in radians per Julian century.
    """
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    args = np.empty((tt.size, 14))
    rates = np.empty((tt.size, 14))
    for i, coeffs in enumerate(_DELAUNAY_ARCSEC):
        value, deriv = _poly(coeffs, tt)
        args[:, i] = np.mod(value * ARCSEC_TO_RAD, TWO_PI)
        rates[:, i] = deriv * ARCSEC_TO_RAD
    for i, (c0, c1) in enumerate(_PLANETARY, start=5):
        args[:, i] = np.mod(c0 + c1 * tt, TWO_PI)
        rates[:, i] = c1
    value, deriv = _poly(_PRECESSION_PA, tt)
    args[:, 13] = value
    rates[:, 13] = deriv
    return args, rates


def _series(
    blocks: tuple[SeriesBlock, ...],
    t: FloatArray,
    args: FloatArray,
    rates: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Sum ``sum_j t**j * sum_i (a_s sin(phi) + a_c cos(phi))`` and its t-derivative [uas]."""
    total = np.zeros_like(t)
    dtotal = np.zeros_like(t)
    for j, blk in enumerate(blocks):
        if blk.a_sin.size == 0:
            continue
        phi = args @ blk.multipliers.T
        phid = rates @ blk.multipliers.T
        s, c = np.sin(phi), np.cos(phi)
        value = s @ blk.a_sin + c @ blk.a_cos
        deriv = (c * phid) @ blk.a_sin - (s * phid) @ blk.a_cos
        total += t**j * value
        dtotal += t**j * deriv
        if j:
            dtotal += j * t ** (j - 1) * value
    return total, dtotal


def _cip_direct(tt: FloatArray) -> FloatArray:
    """Evaluate X, Y, s and their derivatives (rad, rad/century) term by term."""
    out = np.empty((6, tt.size))
    for lo in range(0, tt.size, _CHUNK):
        sl = slice(lo, lo + _CHUNK)
        tc = tt[sl]
        args, rates = fundamental_arguments(tc)
        parts: dict[str, tuple[FloatArray, FloatArray]] = {}
        for name, poly in (("X", _POLY_X), ("Y", _POLY_Y), ("S", _POLY_S)):
            pv, pd = _poly(poly, tc)
            sv, sd = _series(cip_series()[name], tc, args, rates)
            parts[name] = ((pv + sv) * _UAS_TO_RAD, (pd + sd) * _UAS_TO_RAD)
        x, dx = parts["X"]
        y, dy = parts["Y"]
        s_xy, ds_xy = parts["S"]
        out[0, sl], out[1, sl] = x, y
        out[2, sl] = s_xy - x * y / 2.0
        out[3, sl], out[4, sl] = dx, dy
        out[5, sl] = ds_xy - (dx * y + x * dy) / 2.0
    return out


def _cip_hermite(tt: FloatArray) -> FloatArray | None:
    """Cubic-Hermite interpolation of the series from a quarter-day grid, or None if not useful.

    The series contains no terms with periods shorter than a few days, so interpolating
    values and exact derivatives on a 0.25-day grid reproduces X, Y and s to < 0.15
    microarcsecond (checked in the test suite) at a fraction of the cost.
    """
    first = int(np.floor(tt.min() / _GRID_STEP))
    last = int(np.ceil(tt.max() / _GRID_STEP)) + 1
    nodes = np.arange(first, last + 1, dtype=np.float64) * _GRID_STEP
    if tt.size < _GRID_MIN_EPOCHS or nodes.size * 4 > tt.size:
        return None
    grid = _cip_direct(nodes)
    idx = np.clip(np.floor(tt / _GRID_STEP).astype(np.int64) - first, 0, nodes.size - 2)
    u = (tt - nodes[idx]) / _GRID_STEP
    u2, u3 = u * u, u * u * u
    h00, h10, h01, h11 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2
    d00, d10, d01, d11 = 6 * u2 - 6 * u, 3 * u2 - 4 * u + 1, -6 * u2 + 6 * u, 3 * u2 - 2 * u
    out = np.empty((6, tt.size))
    for k in range(3):
        f0, f1 = grid[k, idx], grid[k, idx + 1]
        g0, g1 = grid[k + 3, idx], grid[k + 3, idx + 1]
        out[k] = h00 * f0 + h01 * f1 + _GRID_STEP * (h10 * g0 + h11 * g1)
        out[k + 3] = (d00 * f0 + d01 * f1) / _GRID_STEP + d10 * g0 + d11 * g1
    return out


def cip_xys(
    t: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return the CIP coordinates X, Y and the CIO locator s, with their time derivatives.

    IERS Conventions (2010) eqs. 5.16 with tables 5.2a, 5.2b and 5.2d (IAU 2006
    precession, IAU 2000A_R06 nutation). Long epoch arrays are evaluated on a quarter-day grid
    and Hermite-interpolated, which changes the result by less than 0.15 microarcsecond.

    Args:
        t: TT Julian centuries since J2000, shape ``(N,)``.

    Returns:
        ``(X, Y, s, dX, dY, ds)`` with angles in radians and derivatives in rad/s.
    """
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    out = _cip_hermite(tt) if tt.size else None
    if out is None:
        out = _cip_direct(tt)
    out[3:] /= SECONDS_PER_JULIAN_CENTURY
    return out[0], out[1], out[2], out[3], out[4], out[5]


def c2i_matrix(x: ArrayLike, y: ArrayLike, s: ArrayLike) -> NDArray[np.float64]:
    """GCRS-to-CIRS matrix from X, Y, s (IERS Conventions 2010 eq. 5.10, as SOFA ``c2ixys``).

    Returns:
        Array ``(N, 3, 3)`` such that ``r_cirs = C @ r_gcrs``.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    sa = np.asarray(s, dtype=np.float64)
    r2 = xa * xa + ya * ya
    e = np.where(r2 > 0.0, np.arctan2(ya, xa), 0.0)
    d = np.arctan(np.sqrt(r2 / (1.0 - r2)))
    out: NDArray[np.float64] = rz(-(e + sa)) @ ry(d) @ rz(e)
    return out


def c2i_with_rate(
    x: FloatArray,
    y: FloatArray,
    s: FloatArray,
    dx: FloatArray,
    dy: FloatArray,
    ds: FloatArray,
    step_s: float = 600.0,
) -> tuple[FloatArray, FloatArray]:
    """Return ``C`` and ``dC/dt`` [1/s]; the rate is a central difference of ``C(X, Y, s)``."""
    c0 = c2i_matrix(x, y, s)
    plus = c2i_matrix(x + dx * step_s, y + dy * step_s, s + ds * step_s)
    minus = c2i_matrix(x - dx * step_s, y - dy * step_s, s - ds * step_s)
    return c0, (plus - minus) / (2.0 * step_s)


def earth_rotation_angle(ut1_days: ArrayLike, ut1_seconds: ArrayLike) -> FloatArray:
    """Earth rotation angle [rad, 0..2pi) for UT1 given as days since J2000 plus seconds of day.

    IERS Conventions (2010) eq. 5.15. The split input keeps the angle accurate to well
    below a microarcsecond.
    """
    d = np.asarray(ut1_days, dtype=np.float64)
    f = np.asarray(ut1_seconds, dtype=np.float64) / 86400.0
    turns = f + _ERA_OFFSET + _ERA_RATE_PER_DAY * (d + f)
    out: FloatArray = np.mod(TWO_PI * np.mod(turns, 1.0), TWO_PI)
    return out


def tio_locator(t: ArrayLike) -> FloatArray:
    """TIO locator s' [rad] = -47 uas per century (IERS Conventions 2010 eq. 5.13)."""
    out: FloatArray = np.asarray(t, dtype=np.float64) * _SPRIME_RATE_ARCSEC * ARCSEC_TO_RAD
    return out


def polar_motion_matrix(xp: ArrayLike, yp: ArrayLike, sp: ArrayLike) -> NDArray[np.float64]:
    """TIRS-to-ITRS matrix ``R1(-yp) R2(-xp) R3(s')`` (IERS Conventions 2010 eq. 5.3)."""
    out: NDArray[np.float64] = (
        rx(-np.asarray(yp, dtype=np.float64))
        @ ry(-np.asarray(xp, dtype=np.float64))
        @ rz(np.asarray(sp, dtype=np.float64))
    )
    return out


def gcrs_to_itrs(
    c2i: NDArray[np.float64],
    c2i_rate: NDArray[np.float64],
    era: FloatArray,
    era_rate: FloatArray,
    pom: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compose ``M = W R3(ERA) C`` and its time derivative.

    Args:
        c2i: GCRS-to-CIRS matrices ``(N, 3, 3)``.
        c2i_rate: Their derivatives [1/s].
        era: Earth rotation angle [rad].
        era_rate: dERA/dt [rad/s] (includes the length-of-day correction).
        pom: Polar-motion matrices ``W``. Their (sub-nanoradian per second) rate is neglected.

    Returns:
        ``(M, dM/dt)`` with ``r_itrs = M @ r_gcrs``.
    """
    rot = rz(era)
    m = pom @ rot @ c2i
    dm = pom @ (drz(era) * era_rate[..., None, None] @ c2i + rot @ c2i_rate)
    return m, dm
