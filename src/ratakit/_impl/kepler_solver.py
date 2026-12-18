"""Kepler's equation, anomaly and element conversions, and universal-variable propagation.

Element conversions cover elliptic orbits (``0 <= e < 1``); :func:`propagate_universal`
handles every conic section. References: Vallado, "Fundamentals of Astrodynamics and
Applications" 4th ed., algorithms 1 (Kepler's equation), 9 (RV to COE) and 10 (COE to RV);
Danby, "Fundamentals of Celestial Mechanics" (starting value for Newton's method).

Singular cases follow the usual conventions (Vallado section 2.5):

* circular (``e < ECC_TOL``): argument of perigee 0 and the anomaly is the argument of latitude;
* equatorial (``sin i < INC_TOL``): RAAN 0 and angles are measured from the x axis;
* both: RAAN 0, argument of perigee 0 and the anomaly is the true longitude.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit.errors import OrbitError, PropagationError

FloatArray = NDArray[np.float64]

TWO_PI = 2.0 * np.pi
#: Eccentricities below this are treated as circular when deriving elements from a state.
ECC_TOL = 1e-13
#: ``sin(i)`` below this is treated as equatorial.
INC_TOL = 1e-13
_KEPLER_TOL = 1e-15
_EPS = float(np.finfo(np.float64).eps)
_KEPLER_MAX_ITER = 50


def wrap_2pi(angle: ArrayLike) -> FloatArray:
    """Reduce angles to ``[0, 2*pi)``."""
    a = np.mod(np.asarray(angle, dtype=np.float64), TWO_PI)
    out: FloatArray = np.where(a >= TWO_PI, 0.0, a)
    return out


def _check_elliptic(e: FloatArray) -> None:
    if np.any(~np.isfinite(e)) or np.any(e < 0.0) or np.any(e >= 1.0):
        raise OrbitError("eccentricity must satisfy 0 <= e < 1 (elliptic orbits only)")


def mean_to_eccentric(mean: ArrayLike, e: ArrayLike) -> FloatArray:
    """Solve Kepler's equation ``M = E - e sin E`` for E by Danby-started Newton iteration.

    Args:
        mean: Mean anomaly [rad].
        e: Eccentricity, ``0 <= e < 1``.

    Returns:
        Eccentric anomaly in ``[0, 2*pi)``, accurate to a few ulp.
    """
    m, ecc = np.broadcast_arrays(
        np.asarray(mean, dtype=np.float64), np.asarray(e, dtype=np.float64)
    )
    _check_elliptic(ecc)
    mw = np.mod(m + np.pi, TWO_PI) - np.pi  # (-pi, pi]
    ea = mw + 0.85 * ecc * np.where(np.sin(mw) >= 0.0, 1.0, -1.0)
    for _ in range(_KEPLER_MAX_ITER):
        sin_e, cos_e = np.sin(ea), np.cos(ea)
        f = ea - ecc * sin_e - mw
        # Stop once the residual is at the rounding level of its terms: near periapsis of a
        # nearly parabolic orbit the derivative 1 - e cos E is small, so rounding noise in f
        # alone would keep the step above any fixed tolerance.
        at_rounding = np.abs(f) <= 8.0 * _EPS * (np.abs(ea) + np.abs(mw) + 1.0)
        fp = 1.0 - ecc * cos_e
        fpp = ecc * sin_e
        # Halley step (cubic convergence), guarded against tiny derivatives near e -> 1
        step = np.where(at_rounding, 0.0, f / (fp - 0.5 * f * fpp / fp))
        ea = ea - step
        if np.all(np.abs(step) < _KEPLER_TOL * np.maximum(1.0, np.abs(ea))):
            break
    else:  # pragma: no cover - Halley converges for 0 <= e < 1
        raise OrbitError("Kepler's equation did not converge")
    return wrap_2pi(ea)


def eccentric_to_mean(ea: ArrayLike, e: ArrayLike) -> FloatArray:
    """Mean anomaly ``M = E - e sin E`` in ``[0, 2*pi)``."""
    ecc = np.asarray(e, dtype=np.float64)
    _check_elliptic(ecc)
    ev = np.asarray(ea, dtype=np.float64)
    return wrap_2pi(ev - ecc * np.sin(ev))


def eccentric_to_true(ea: ArrayLike, e: ArrayLike) -> FloatArray:
    """Return the true anomaly for an eccentric anomaly: ``atan2(sqrt(1-e^2) sin E, cos E - e)``."""
    ecc = np.asarray(e, dtype=np.float64)
    _check_elliptic(ecc)
    ev = np.asarray(ea, dtype=np.float64)
    return wrap_2pi(np.arctan2(np.sqrt(1.0 - ecc * ecc) * np.sin(ev), np.cos(ev) - ecc))


def true_to_eccentric(nu: ArrayLike, e: ArrayLike) -> FloatArray:
    """Eccentric anomaly from true anomaly, ``atan2(sqrt(1-e^2) sin nu, e + cos nu)``."""
    ecc = np.asarray(e, dtype=np.float64)
    _check_elliptic(ecc)
    nv = np.asarray(nu, dtype=np.float64)
    return wrap_2pi(np.arctan2(np.sqrt(1.0 - ecc * ecc) * np.sin(nv), ecc + np.cos(nv)))


def mean_to_true(mean: ArrayLike, e: ArrayLike) -> FloatArray:
    """Return the true anomaly for a mean anomaly."""
    return eccentric_to_true(mean_to_eccentric(mean, e), e)


def true_to_mean(nu: ArrayLike, e: ArrayLike) -> FloatArray:
    """Mean anomaly from true anomaly."""
    return eccentric_to_mean(true_to_eccentric(nu, e), e)


def stumpff(psi: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Return the Stumpff functions ``(c2, c3)`` of ``psi``.

    ``c2 = (1 - cos sqrt(psi)) / psi`` and ``c3 = (sqrt(psi) - sin sqrt(psi)) / psi^1.5``,
    continued analytically to ``psi < 0`` with hyperbolic functions. For ``|psi| < 1`` the
    power series ``c2 = sum (-psi)^k / (2k+2)!``, ``c3 = sum (-psi)^k / (2k+3)!`` is used,
    which avoids the cancellation of the closed forms near zero.
    """
    x = np.asarray(psi, dtype=np.float64)
    series = np.abs(x) < 1.0
    xs = np.where(series, x, 0.0)
    c2s = np.zeros_like(x)
    c3s = np.zeros_like(x)
    for k in range(11, -1, -1):  # Horner in (-psi)
        c2s = 1.0 / math.factorial(2 * k + 2) - xs * c2s
        c3s = 1.0 / math.factorial(2 * k + 3) - xs * c3s
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pos = x > 0.0
        root = np.sqrt(np.where(pos, x, 1.0))
        c2p = (1.0 - np.cos(root)) / np.where(pos, x, 1.0)
        c3p = (root - np.sin(root)) / root**3
        neg = x < 0.0
        rootn = np.sqrt(np.where(neg, -x, 1.0))
        c2n = (np.cosh(rootn) - 1.0) / np.where(neg, -x, 1.0)
        c3n = (np.sinh(rootn) - rootn) / rootn**3
    c2 = np.where(series, c2s, np.where(pos, c2p, c2n))
    c3 = np.where(series, c3s, np.where(pos, c3p, c3n))
    return c2, c3


#: Orbits with |r/a| below this are treated as parabolas when choosing a starting value.
_PARABOLIC_EPS = 1e-6


def inverse_semi_major_axis(r0: FloatArray, v0: FloatArray, gm: float) -> FloatArray:
    """Return ``1/a = 2/r - v^2/mu`` [1/m]: positive for an ellipse, negative for a hyperbola."""
    r0m = np.linalg.norm(r0, axis=-1)
    v2 = np.sum(v0 * v0, axis=-1)
    out: FloatArray = 2.0 / r0m - v2 / gm
    return out


def period_from_state(r0: ArrayLike, v0: ArrayLike, gm: float) -> FloatArray:
    """Return the orbital period [s] of states, or ``inf`` for parabolic and hyperbolic orbits.

    Uses the same evaluation of ``1/a`` as :func:`propagate_universal`, so propagating by
    exactly this period returns the initial state.
    """
    r = np.asarray(r0, dtype=np.float64)
    v = np.asarray(v0, dtype=np.float64)
    alpha = inverse_semi_major_axis(r, v, gm)
    ellipse = alpha * np.linalg.norm(r, axis=-1) > _PARABOLIC_EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        out: FloatArray = np.where(
            ellipse, 2.0 * np.pi / (math.sqrt(gm) * np.where(ellipse, alpha, 1.0) ** 1.5), np.inf
        )
    return out


_UNIVERSAL_TOL = 1e-14
_UNIVERSAL_MAX_ITER = 100


def _universal_initial_guess(
    r0: FloatArray, vr0: FloatArray, alpha: FloatArray, dt: FloatArray, gm: float, h2: FloatArray
) -> FloatArray:
    """Return a starting universal anomaly (Vallado algorithm 8) for any conic."""
    sqrt_mu = math.sqrt(gm)
    eps = alpha * r0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        elliptic = sqrt_mu * dt * alpha
        # Barker's equation for the parabola: chi = sqrt(p) * 2 / tan(2 w), tan(w)^3 = tan(s)
        p = h2 / gm
        s = 0.5 * np.arctan(
            1.0
            / np.where(p > 0.0, 3.0 * np.sqrt(gm / np.maximum(p, 1e-300) ** 3) * dt / 2.0, np.inf)
        )
        w = np.arctan(np.cbrt(np.tan(s)))
        parabolic = np.sqrt(p) * 2.0 / np.tan(2.0 * w)
        a = 1.0 / np.where(alpha != 0.0, alpha, np.inf)
        sign = np.where(dt >= 0.0, 1.0, -1.0)
        denom = r0 * vr0 + sign * np.sqrt(-gm * a) * (1.0 - r0 * alpha)
        hyperbolic = sign * np.sqrt(-a) * np.log(-2.0 * gm * alpha * dt / denom)
    fallback = sqrt_mu * dt / r0
    guess = np.where(
        eps > _PARABOLIC_EPS, elliptic, np.where(eps < -_PARABOLIC_EPS, hyperbolic, parabolic)
    )
    return np.where(np.isfinite(guess), guess, fallback)


def propagate_universal(
    r0: ArrayLike, v0: ArrayLike, dt: ArrayLike, gm: float
) -> tuple[FloatArray, FloatArray]:
    """Propagate two-body motion with universal variables (any conic section).

    Solves the universal Kepler equation by Laguerre-Conway iteration and applies the
    Lagrange f and g functions (Vallado "Fundamentals of Astrodynamics and Applications"
    algorithm 8; Conway, "Laguerre-Conway iteration for Kepler's equation", 1986).
    Elliptic motion is reduced modulo the period first, so a whole number of periods
    returns the initial state exactly.

    Args:
        r0: Initial positions ``(..., 3)`` [m].
        v0: Initial velocities ``(..., 3)`` [m/s].
        dt: Time since the initial state [s] (negative propagates backward); broadcastable
            against the leading dimensions of ``r0``.
        gm: Gravitational parameter [m^3/s^2].

    Returns:
        ``(r, v)`` arrays with the broadcast shape.

    Raises:
        PropagationError: For zero radius, or if the iteration does not converge (for example
            hyperbolic motion over such a long span that the result overflows).
    """
    r0v, v0v = np.broadcast_arrays(
        np.asarray(r0, dtype=np.float64), np.asarray(v0, dtype=np.float64)
    )
    dtv = np.asarray(dt, dtype=np.float64)
    lead = np.broadcast_shapes(r0v.shape[:-1], dtv.shape)
    r0v, v0v = np.broadcast_to(r0v, (*lead, 3)), np.broadcast_to(v0v, (*lead, 3))
    dtv = np.broadcast_to(dtv, lead)
    r0m = np.linalg.norm(r0v, axis=-1)
    if np.any(~(r0m > 0.0)) or not np.all(np.isfinite(dtv)):
        raise PropagationError("initial radius must be positive and times finite")
    rv = np.sum(r0v * v0v, axis=-1)
    h2 = np.sum(np.cross(r0v, v0v) ** 2, axis=-1)
    alpha = inverse_semi_major_axis(r0v, v0v, gm)  # > 0 ellipse, 0 parabola, < 0 hyperbola
    sqrt_mu = math.sqrt(gm)

    # Whole periods change nothing for an ellipse: keep |dt| <= P / 2 for accuracy.
    ellipse = alpha * r0m > _PARABOLIC_EPS
    period = np.where(ellipse, period_from_state(r0v, v0v, gm), 1.0)
    dt_red = np.where(ellipse, dtv - period * np.round(dtv / period), dtv)

    sigma0 = rv / sqrt_mu
    chi = _universal_initial_guess(r0m, rv / r0m, alpha, dt_red, gm, h2)
    converged = np.zeros(lead, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(_UNIVERSAL_MAX_ITER):
            psi = alpha * chi * chi
            c2, c3 = stumpff(psi)
            f = sigma0 * chi * chi * c2 + (1.0 - alpha * r0m) * chi**3 * c3 + r0m * chi
            f = f - sqrt_mu * dt_red
            fp = chi * chi * c2 + sigma0 * chi * (1.0 - psi * c3) + r0m * (1.0 - psi * c2)
            fpp = chi * (1.0 - psi * c3) + sigma0 * (1.0 - psi * c2)
            disc = np.sqrt(np.abs(16.0 * fp * fp - 20.0 * f * fpp))
            step = np.where(converged, 0.0, 5.0 * f / (fp + disc))
            chi = chi - step
            converged = converged | (np.abs(step) <= _UNIVERSAL_TOL * np.maximum(1.0, np.abs(chi)))
            if converged.all():
                break
        psi = alpha * chi * chi
        c2, c3 = stumpff(psi)
        r_mag = chi * chi * c2 + sigma0 * chi * (1.0 - psi * c3) + r0m * (1.0 - psi * c2)
        fcoef = 1.0 - chi * chi * c2 / r0m
        gcoef = dt_red - chi**3 * c3 / sqrt_mu
        fdot = sqrt_mu * chi * (psi * c3 - 1.0) / (r_mag * r0m)
        gdot = 1.0 - chi * chi * c2 / r_mag
        r = fcoef[..., None] * r0v + gcoef[..., None] * v0v
        v = fdot[..., None] * r0v + gdot[..., None] * v0v
    if not converged.all() or not (np.all(np.isfinite(r)) and np.all(np.isfinite(v))):
        raise PropagationError("universal Kepler iteration did not converge or overflowed")
    return r, v


def keplerian_to_cartesian(
    a: ArrayLike,
    e: ArrayLike,
    i: ArrayLike,
    raan: ArrayLike,
    argp: ArrayLike,
    nu: ArrayLike,
    gm: float,
) -> FloatArray:
    """Convert Keplerian elements (true anomaly) to ``[x, y, z, vx, vy, vz]``.

    Args:
        a: Semi-major axis [m], positive.
        e: Eccentricity, ``0 <= e < 1``.
        i: Inclination [rad].
        raan: Right ascension of the ascending node [rad].
        argp: Argument of perigee [rad].
        nu: True anomaly [rad].
        gm: Gravitational parameter [m^3/s^2].

    Returns:
        Array ``(..., 6)`` in metres and metres per second.
    """
    av, ev, iv, ov, wv, nv = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.float64) for x in (a, e, i, raan, argp, nu))
    )
    _check_elliptic(ev)
    if np.any(~(av > 0.0)):
        raise OrbitError("semi-major axis must be positive for an elliptic orbit")
    p = av * (1.0 - ev * ev)
    cn, sn = np.cos(nv), np.sin(nv)
    r = p / (1.0 + ev * cn)
    vfac = np.sqrt(gm / p)
    # Perifocal position and velocity
    xp, yp = r * cn, r * sn
    vxp, vyp = -vfac * sn, vfac * (ev + cn)
    co, so = np.cos(ov), np.sin(ov)
    cw, sw = np.cos(wv), np.sin(wv)
    ci, si = np.cos(iv), np.sin(iv)
    # Columns of the perifocal-to-inertial rotation R3(-raan) R1(-i) R3(-argp)
    p_hat = np.stack([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si], axis=-1)
    q_hat = np.stack([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si], axis=-1)
    pos = xp[..., None] * p_hat + yp[..., None] * q_hat
    vel = vxp[..., None] * p_hat + vyp[..., None] * q_hat
    out: FloatArray = np.concatenate([pos, vel], axis=-1)
    return out


def cartesian_to_keplerian(
    pv: ArrayLike, gm: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Convert states to Keplerian elements ``(a, e, i, raan, argp, nu)`` (true anomaly).

    Angles are in ``[0, 2*pi)`` except the inclination, which is in ``[0, pi]``. Singular
    cases (circular and/or equatorial) use the conventions in the module docstring.

    Args:
        pv: States ``(..., 6)`` in m and m/s.
        gm: Gravitational parameter [m^3/s^2].

    Raises:
        OrbitError: For parabolic or hyperbolic states, or zero angular momentum.
    """
    state = np.asarray(pv, dtype=np.float64)
    if state.shape[-1] != 6:
        raise OrbitError("states must have shape (..., 6)")
    r, v = state[..., :3], state[..., 3:]
    rmag = np.linalg.norm(r, axis=-1)
    v2 = np.sum(v * v, axis=-1)
    h = np.cross(r, v)
    hmag = np.linalg.norm(h, axis=-1)
    if np.any(~(hmag > 0.0)) or np.any(~(rmag > 0.0)):
        raise OrbitError("state has zero position or zero angular momentum")
    energy = 0.5 * v2 - gm / rmag
    if np.any(~(energy < 0.0)):
        raise OrbitError("state is parabolic or hyperbolic; Keplerian elements need e < 1")
    a = -gm / (2.0 * energy)
    evec = ((v2 - gm / rmag)[..., None] * r - np.sum(r * v, axis=-1)[..., None] * v) / gm
    e = np.linalg.norm(evec, axis=-1)
    if np.any(e >= 1.0):
        raise OrbitError("state is not on an elliptic orbit (e >= 1)")
    h_hat = h / hmag[..., None]
    inc = np.arctan2(np.hypot(h[..., 0], h[..., 1]), h[..., 2])

    node = np.stack([-h[..., 1], h[..., 0], np.zeros_like(hmag)], axis=-1)
    node_mag = np.linalg.norm(node, axis=-1)
    equatorial = node_mag / hmag < INC_TOL
    x_axis = np.broadcast_to(np.array([1.0, 0.0, 0.0]), node.shape)
    n_hat = np.where(
        equatorial[..., None], x_axis, node / np.where(equatorial, 1.0, node_mag)[..., None]
    )
    raan = wrap_2pi(np.arctan2(n_hat[..., 1], n_hat[..., 0]))

    circular = e < ECC_TOL
    e_hat = evec / np.where(circular, 1.0, e)[..., None]
    p_hat = np.where(circular[..., None], n_hat, e_hat)
    argp = wrap_2pi(
        np.arctan2(np.sum(p_hat * np.cross(h_hat, n_hat), axis=-1), np.sum(p_hat * n_hat, axis=-1))
    )
    nu = wrap_2pi(
        np.arctan2(np.sum(r * np.cross(h_hat, p_hat), axis=-1), np.sum(r * p_hat, axis=-1))
    )
    return a, e, inc, raan, argp, nu
