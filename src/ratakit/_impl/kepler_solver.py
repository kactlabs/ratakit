"""Kepler's equation, anomaly conversions and Cartesian <-> Keplerian element conversions.

Elliptic orbits only (``0 <= e < 1``). References: Vallado, "Fundamentals of Astrodynamics and
Applications" 4th ed., algorithms 1 (Kepler's equation), 9 (RV to COE) and 10 (COE to RV);
Danby, "Fundamentals of Celestial Mechanics" (starting value for Newton's method).

Singular cases follow the usual conventions (Vallado section 2.5):

* circular (``e < ECC_TOL``): argument of perigee 0 and the anomaly is the argument of latitude;
* equatorial (``sin i < INC_TOL``): RAAN 0 and angles are measured from the x axis;
* both: RAAN 0, argument of perigee 0 and the anomaly is the true longitude.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit.errors import OrbitError

FloatArray = NDArray[np.float64]

TWO_PI = 2.0 * np.pi
#: Eccentricities below this are treated as circular when deriving elements from a state.
ECC_TOL = 1e-13
#: ``sin(i)`` below this is treated as equatorial.
INC_TOL = 1e-13
_KEPLER_TOL = 1e-15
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
        fp = 1.0 - ecc * cos_e
        fpp = ecc * sin_e
        # Halley step (cubic convergence), guarded against tiny derivatives near e -> 1
        step = f / (fp - 0.5 * f * fpp / fp)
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
