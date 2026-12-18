"""Validation of the universal-variable propagator against closed-form two-body solutions."""

import math
from collections.abc import Callable

import numpy as np
import pytest

from ratakit._impl import kepler_solver as ks

GM = 3.986004415e14
RNG = np.random.default_rng(20240301)
REL_TOL = 1e-12


def _hyperbolic_reference(q: float, ecc: float, dt: float) -> np.ndarray:
    """Position from the hyperbolic Kepler equation ``M = e sinh H - H`` for a perigee start."""
    a_abs = q / (ecc - 1.0)
    mean = math.sqrt(GM / a_abs**3) * dt
    h = (
        math.asinh(mean / ecc)
        if abs(mean) < 1.0
        else math.copysign(math.log(2 * abs(mean) / ecc), mean)
    )
    for _ in range(100):
        step = (ecc * math.sinh(h) - h - mean) / (ecc * math.cosh(h) - 1.0)
        h -= step
        if abs(step) < 1e-15 * max(1.0, abs(h)):
            break
    return np.array(
        [a_abs * (ecc - math.cosh(h)), a_abs * math.sqrt(ecc**2 - 1.0) * math.sinh(h), 0.0]
    )


def test_hyperbolic_orbits_match_the_hyperbolic_kepler_equation(
    record_validation: Callable[..., None],
) -> None:
    for _ in range(500):
        q = RNG.uniform(6.6e6, 2e7)
        ecc = RNG.uniform(1.0005, 8.0)
        v_perigee = math.sqrt(GM * (1.0 + ecc) / q)
        dt = RNG.uniform(-3.0, 3.0) * 86400.0
        r, _ = ks.propagate_universal([q, 0, 0], [0, v_perigee, 0], dt, GM)
        expected = _hyperbolic_reference(q, ecc, dt)
        error = float(np.linalg.norm(r - expected) / np.linalg.norm(expected))
        record_validation(
            "Keplerian propagation", "Hyperbolic orbits (universal variables)",
            "hyperbolic Kepler equation", "500 orbits, e 1.0005-8, +-3 days", REL_TOL, error,
            "relative position",
        )  # fmt: skip
        assert error < REL_TOL


def test_parabolic_orbits_match_barkers_equation(record_validation: Callable[..., None]) -> None:
    for _ in range(500):
        q = RNG.uniform(6.6e6, 2e7)
        p = 2.0 * q
        nu = RNG.uniform(-3.0, 3.0)
        d = math.tan(nu / 2.0)
        dt = 0.5 * math.sqrt(p**3 / GM) * (d + d**3 / 3.0)  # Barker's equation
        expected = p / (1.0 + math.cos(nu)) * np.array([math.cos(nu), math.sin(nu), 0.0])
        r, _ = ks.propagate_universal([q, 0, 0], [0, math.sqrt(2 * GM / q), 0], dt, GM)
        error = float(np.linalg.norm(r - expected) / np.linalg.norm(expected))
        record_validation(
            "Keplerian propagation", "Parabolic orbits (universal variables)", "Barker's equation",
            "500 orbits, true anomaly up to 172 deg", REL_TOL, error, "relative position",
        )  # fmt: skip
        assert error < REL_TOL


def test_elliptic_orbits_match_keplers_equation(record_validation: Callable[..., None]) -> None:
    n = 5000
    a = RNG.uniform(6.7e6, 4.2e7, n)
    e = RNG.uniform(0.0, 0.99, n)
    i = RNG.uniform(0.01, 3.1, n)
    raan, argp, nu = RNG.uniform(0.0, 2 * np.pi, (3, n))
    pv = ks.keplerian_to_cartesian(a, e, i, raan, argp, nu, GM)
    a_s, e_s, i_s, raan_s, argp_s, nu_s = ks.cartesian_to_keplerian(pv, GM)
    mean_motion = np.sqrt(GM / a_s**3)
    dt = RNG.uniform(-3.0, 3.0, n) * 2 * np.pi / mean_motion
    mean = ks.true_to_mean(nu_s, e_s) + mean_motion * dt
    expected = ks.keplerian_to_cartesian(
        a_s, e_s, i_s, raan_s, argp_s, ks.mean_to_true(np.mod(mean, 2 * np.pi), e_s), GM
    )
    r, v = ks.propagate_universal(pv[:, :3], pv[:, 3:], dt, GM)
    r_err = np.linalg.norm(r - expected[:, :3], axis=1) / np.linalg.norm(expected[:, :3], axis=1)
    v_err = np.linalg.norm(v - expected[:, 3:], axis=1) / np.linalg.norm(expected[:, 3:], axis=1)
    record_validation(
        "Keplerian propagation", "Elliptic orbits (universal variables)", "Kepler's equation",
        "5,000 orbits, e < 0.99, +-3 periods", 1e-9, float(r_err.max()), "relative position",
    )  # fmt: skip
    assert r_err.max() < 1e-9
    assert v_err.max() < 1e-9


def test_two_body_integrals_are_conserved_for_every_conic() -> None:
    q = 7.0e6
    for ecc in (0.0, 0.3, 0.99, 1.0, 1.0 + 1e-9, 1.0 - 1e-9, 1.5, 6.0):
        r0 = np.array([q, 0.0, 0.0])
        v0 = np.array([0.0, math.sqrt(GM * (1.0 + ecc) / q), 0.0])
        for dt in (1.0, 600.0, 5.0e4, -5.0e4, 1.0e6):
            r, v = ks.propagate_universal(r0, v0, dt, GM)
            energy0 = 0.5 * v0 @ v0 - GM / q
            energy1 = 0.5 * v @ v - GM / np.linalg.norm(r)
            assert abs(energy1 - energy0) < 1e-11 * GM / q
            h0, h1 = np.cross(r0, v0), np.cross(r, v)
            assert np.linalg.norm(h1 - h0) < 1e-11 * np.linalg.norm(h0)


def test_rectilinear_fall_matches_the_energy_equation() -> None:
    r0, speed = 7.0e6, 3.0e3
    r, v = ks.propagate_universal([r0, 0, 0], [speed, 0, 0], 600.0, GM)
    # radial motion: v^2/2 - mu/r is constant
    assert 0.5 * v[0] ** 2 - GM / r[0] == pytest.approx(0.5 * speed**2 - GM / r0, rel=1e-12)
    assert abs(r[1]) == abs(r[2]) == 0.0


def test_universal_solution_reproduces_a_numerically_integrated_orbit(
    record_validation: Callable[..., None],
) -> None:
    # Independent check: integrate the two-body equations with an RK4 (small steps).
    r0 = np.array([7.0e6, 0.0, 1.0e6])
    v0 = np.array([-500.0, 7.2e3, 800.0])

    def accel(r: np.ndarray) -> np.ndarray:
        return -GM * r / np.linalg.norm(r) ** 3

    r, v = r0.copy(), v0.copy()
    h = 0.5
    for _ in range(int(3600 / h)):
        k1r, k1v = v, accel(r)
        k2r, k2v = v + 0.5 * h * k1v, accel(r + 0.5 * h * k1r)
        k3r, k3v = v + 0.5 * h * k2v, accel(r + 0.5 * h * k2r)
        k4r, k4v = v + h * k3v, accel(r + h * k3r)
        r = r + h / 6.0 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    r_u, v_u = ks.propagate_universal(r0, v0, 3600.0, GM)
    record_validation(
        "Keplerian propagation", "Two-body motion", "independent RK4 integration (0.5 s steps)",
        "1 hour LEO", 1.0, float(np.linalg.norm(r_u - r)) * 1e3, "mm",
    )  # fmt: skip
    assert np.linalg.norm(r_u - r) < 1e-3  # RK4 truncation error dominates
    assert np.linalg.norm(v_u - v) < 1e-6
