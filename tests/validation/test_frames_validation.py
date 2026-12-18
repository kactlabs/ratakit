"""Validation of frame transformations against ERFA/SOFA and Vallado's Example 3-15.

ERFA (BSD licence) is the independent implementation of the same IAU models. Orekit
fixtures need orekit_jpype and are not generated here.
"""

from collections.abc import Callable

import numpy as np
import pytest

from ratakit import DataContext, Epoch, EpochArray, Frame, transform_states
from ratakit._impl import iau2006, teme
from ratakit._impl.rotations import rz
from ratakit.frames import rotation

erfa = pytest.importorskip("erfa")

ARCSEC = np.pi / 648000.0
# 1 mm at a 7000 km LEO radius expressed as a rotation angle.
ONE_MM_AT_LEO_RAD = 1e-3 / 7.0e6

ISO_TIMES = [
    "1980-03-01T06:00:00",
    "2004-04-06T07:51:28.386009",
    "2010-07-01T12:00:00",
    "2020-02-29T23:59:59.5",
    "2024-11-05T03:14:15.926535",
]


def _erfa_times(iso: str, dut1: float) -> tuple[float, float, float, float]:
    utc1, utc2 = erfa.dtf2d(
        "UTC",
        int(iso[:4]),
        int(iso[5:7]),
        int(iso[8:10]),
        int(iso[11:13]),
        int(iso[14:16]),
        float(iso[17:]),
    )
    tai1, tai2 = erfa.utctai(utc1, utc2)
    tt1, tt2 = erfa.taitt(tai1, tai2)
    ut1, ut2 = erfa.utcut1(utc1, utc2, dut1)
    return tt1, tt2, ut1, ut2


# ---- components ------------------------------------------------------------------
def test_fundamental_arguments_match_erfa() -> None:
    t = np.array([-0.9, -0.1, 0.0, 0.2634, 0.9])
    args, _ = iau2006.fundamental_arguments(t)
    ref = np.stack(
        [
            erfa.fal03(t),
            erfa.falp03(t),
            erfa.faf03(t),
            erfa.fad03(t),
            erfa.faom03(t),
            erfa.fame03(t),
            erfa.fave03(t),
            erfa.fae03(t),
            erfa.fama03(t),
            erfa.faju03(t),
            erfa.fasa03(t),
            erfa.faur03(t),
            erfa.fane03(t),
            erfa.fapa03(t),
        ],
        axis=1,
    )
    diff = np.mod(args - ref + np.pi, 2 * np.pi) - np.pi
    diff[:, 13] = args[:, 13] - ref[:, 13]
    assert np.abs(diff).max() < 1e-11


def test_cip_series_agrees_with_erfa_within_2_microarcseconds(
    record_validation: Callable[..., None],
) -> None:
    jd = 2451545.0 + np.linspace(-20000.0, 20000.0, 400)
    x, y, s, *_ = iau2006.cip_xys((jd - 2451545.0) / 36525.0)
    rx_, ry_, rs_ = erfa.xys06a(jd, 0.0)
    error_uas = max(np.abs(a - b).max() for a, b in ((x, rx_), (y, ry_), (s, rs_))) / ARCSEC * 1e6
    record_validation(
        "Frames", "CIP X, Y and CIO locator s (IAU 2006/2000A)", "ERFA xys06a",
        "400 epochs, 1945-2055", 2.0, error_uas, "uas",
    )  # fmt: skip
    assert error_uas < 2.0


def test_cip_derivatives_match_finite_differences() -> None:
    t = np.array([-0.5, 0.0, 0.13, 0.7])
    h = 3600.0 / (36525 * 86400)
    _, _, _, dx, dy, ds = iau2006.cip_xys(t)
    plus, minus = iau2006.cip_xys(t + h), iau2006.cip_xys(t - h)
    for k, d in enumerate((dx, dy, ds)):
        fd = (plus[k] - minus[k]) / (2 * h * 36525 * 86400)
        assert np.abs(d - fd).max() < 1e-3 * np.abs(d).max()


def test_hermite_grid_matches_direct_evaluation_within_0_15_microarcseconds(
    record_validation: Callable[..., None],
) -> None:
    t = np.sort(np.random.default_rng(5).uniform(-0.02, 0.02, 20000))
    fast = iau2006.cip_xys(t)  # long arrays take the grid path
    direct = iau2006._cip_direct(t[::25])
    error_uas = max(np.abs(fast[k][::25] - direct[k]).max() for k in range(3)) / ARCSEC * 1e6
    record_validation(
        "Frames", "Quarter-day CIP interpolation grid", "direct series evaluation",
        "20,000 epochs over 4 years", 0.15, error_uas, "uas",
    )  # fmt: skip
    assert error_uas < 0.15


def test_era_and_polar_motion_match_erfa() -> None:
    jd = np.array([2450000.3, 2455000.75, 2459000.1])
    d = np.floor(jd - 2451545.0)
    f = (jd - 2451545.0 - d) * 86400.0
    assert np.abs(iau2006.earth_rotation_angle(d, f) - erfa.era00(jd, 0.0)).max() < 1e-9
    xp, yp, sp = 1.2e-6, -3.4e-6, -4.7e-11
    ref = erfa.pom00(xp, yp, sp)
    assert np.abs(iau2006.polar_motion_matrix([xp], [yp], [sp])[0] - ref).max() < 1e-15


def test_classical_matrices_match_erfa(record_validation: Callable[..., None]) -> None:
    jd = 2451545.0 + np.array([-9000.3, -1.5, 0.0, 4000.25, 9500.9])
    t = (jd - 2451545.0) / 36525.0
    assert np.abs(teme.frame_bias_matrix() - erfa.bp06(2451545.0, 0.0)[0]).max() < 1e-15
    worst = float(np.abs(teme.frame_bias_matrix() - erfa.bp06(2451545.0, 0.0)[0]).max())
    for i, j in enumerate(jd):
        worst = max(
            worst,
            float(np.abs(teme.precession_matrix_1976(t)[i] - erfa.pmat76(j, 0.0)).max()),
            float(np.abs(teme.nutation_matrix_1980(t)[i] - erfa.nutm80(j, 0.0)).max()),
        )
        assert np.abs(teme.precession_matrix_1976(t)[i] - erfa.pmat76(j, 0.0)).max() < 1e-15
        assert np.abs(teme.nutation_matrix_1980(t)[i] - erfa.nutm80(j, 0.0)).max() < 1e-15
        assert abs(teme.mean_obliquity_1980(t)[i] - erfa.obl80(j, 0.0)) < 1e-15
        dpsi, deps = erfa.nut80(j, 0.0)
        assert abs(teme.nutation_1980(t)[0][i] - dpsi) < 1e-15
        assert abs(teme.nutation_1980(t)[1][i] - deps) < 1e-15
    record_validation(
        "Frames", "Bias, IAU 1976 precession and IAU 1980 nutation matrices",
        "ERFA bp06, pmat76, nutm80", "5 epochs, 1975-2026", 1e-15, worst, "matrix element",
    )  # fmt: skip


# ---- full transformations -------------------------------------------------------
@pytest.mark.parametrize("iso", ISO_TIMES)
def test_gcrf_itrf_matches_erfa_c2t06a_within_1_mm_at_leo(
    iso: str, make_context: Callable[..., DataContext], record_validation: Callable[..., None]
) -> None:
    xp, yp, dut1 = 0.1234, 0.3456, -0.4321
    ctx = make_context(xp=xp, yp=yp, dut1=dut1)
    ours, _ = rotation(Frame.GCRF, Frame.ITRF, Epoch.from_iso(iso), ctx)
    ref = erfa.c2t06a(*_erfa_times(iso, dut1), xp * ARCSEC, yp * ARCSEC)
    error_mm = float(np.abs(ours[0] - ref).max()) * 7.0e6 * 1e3
    record_validation(
        "Frames", "GCRF to ITRF rotation (IAU 2006/2000A, CIO based)", "ERFA c2t06a, same EOP",
        "5 epochs 1980-2024, expressed at a 7000 km radius", 1.0, error_mm, "mm",
    )  # fmt: skip
    assert np.abs(ours[0] - ref).max() < ONE_MM_AT_LEO_RAD / 10


def test_celestial_pole_offsets_are_applied(make_context: Callable[..., DataContext]) -> None:
    e = Epoch.from_iso("2010-07-01T12:00:00")
    base, _ = rotation(Frame.GCRF, Frame.ITRF, e, make_context())
    shifted, _ = rotation(Frame.GCRF, Frame.ITRF, e, make_context(dx=1.0, dy=0.0))
    # 1 mas rotates the pole by ~4.85e-9 rad.
    assert 4.0e-9 < np.abs(shifted - base).max() < 6.0e-9


@pytest.mark.parametrize("iso", ISO_TIMES)
def test_teme_matches_erfa_chain(iso: str, record_validation: Callable[..., None]) -> None:
    e = Epoch.from_iso(iso)
    jd = 2451545.0 + (e.days + (e.seconds + 32.184) / 86400.0)
    dpsi, _ = erfa.nut80(jd, 0.0)
    eqe = dpsi * np.cos(erfa.obl80(jd, 0.0))
    chain = rz(eqe) @ erfa.nutm80(jd, 0.0) @ erfa.pmat76(jd, 0.0) @ erfa.bp06(2451545.0, 0.0)[0]
    ours, _ = rotation(Frame.GCRF, Frame.TEME, e)
    error_mm = float(np.abs(ours[0] - chain).max()) * 7.0e6 * 1e3
    record_validation(
        "Frames", "GCRF to TEME rotation", "ERFA IAU 1976/1980 chain with equation of equinoxes",
        "5 epochs 1980-2024, expressed at a 7000 km radius", 1.0, error_mm, "mm",
    )  # fmt: skip
    assert np.abs(ours[0] - chain).max() < 1e-12  # 1e-12 rad = 0.007 mm at LEO


def test_vallado_example_3_15_itrf_to_gcrf(
    make_context: Callable[..., DataContext], record_validation: Callable[..., None]
) -> None:
    # Vallado, Fundamentals of Astrodynamics and Applications, 4th ed., Example 3-15:
    # 2004-04-06 07:51:28.386009 UTC, dUT1 = -0.4399619 s, xp = -0.140682", yp = 0.333309",
    # dX = -0.205 mas, dY = -0.136 mas.
    ctx = make_context(xp=-0.140682, yp=0.333309, dut1=-0.4399619, dx=-0.000205, dy=-0.000136)
    itrf = np.array(
        [-1033.4793830, 7901.2952754, 6380.3565958, -3.225636520, -2.872451450, 5.531924446]
    )
    gcrf = transform_states(
        itrf * 1e3, Epoch.from_iso("2004-04-06T07:51:28.386009"), Frame.ITRF, Frame.GCRF, ctx
    )
    expected = np.array(
        [5102.5089600, 6123.0114038, 6378.1369252, -4.743220157, 0.790536497, 5.533755727]
    )
    # The published example uses EOP rounded to a few digits: agreement to ~1 cm / 1e-8 km/s.
    record_validation(
        "Frames", "ITRF to GCRF position", "Vallado, Example 3-15", "2004-04-06, LEO state",
        20.0, float(np.abs(gcrf[:3] / 1e3 - expected[:3]).max()) * 1e6, "mm",
    )  # fmt: skip
    record_validation(
        "Frames", "ITRF to GCRF velocity", "Vallado, Example 3-15", "2004-04-06, LEO state",
        50.0, float(np.abs(gcrf[3:] / 1e3 - expected[3:]).max()) * 1e6, "mm/s",
    )  # fmt: skip
    assert np.abs(gcrf[:3] / 1e3 - expected[:3]).max() < 2e-5
    assert np.abs(gcrf[3:] / 1e3 - expected[3:]).max() < 5e-8


def test_vallado_example_3_15_tod_within_theory_differences(
    make_context: Callable[..., DataContext], record_validation: Callable[..., None]
) -> None:
    # Vallado's TOD uses IAU-76/FK5 with dPsi/dEps corrections to match the 2000A result;
    # without those corrections the classical chain differs by < 1 m.
    ctx = make_context(xp=-0.140682, yp=0.333309, dut1=-0.4399619, dx=-0.000205, dy=-0.000136)
    itrf = np.array(
        [-1033.4793830, 7901.2952754, 6380.3565958, -3.225636520, -2.872451450, 5.531924446]
    )
    tod = transform_states(
        itrf * 1e3, Epoch.from_iso("2004-04-06T07:51:28.386009"), Frame.ITRF, Frame.TOD, ctx
    )
    expected = np.array([5094.5147804, 6127.3664612, 6380.3445328]) * 1e3
    record_validation(
        "Frames", "ITRF to TOD position (IAU 1980, no dPsi/dEps)", "Vallado, Example 3-15",
        "2004-04-06, LEO state", 1.0, float(np.abs(tod[:3] - expected).max()), "m",
    )  # fmt: skip
    assert np.abs(tod[:3] - expected).max() < 1.0


def test_gcrf_to_itrf_1e5_epochs_is_fast_and_vectorized() -> None:
    import time

    epochs = Epoch.range(Epoch.from_iso("2024-01-01"), duration_s=86400.0, step_s=86400.0 / 100000)
    states = np.tile([7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0], (len(epochs), 1))
    start = time.perf_counter()
    out = transform_states(states, epochs, Frame.GCRF, Frame.ITRF)
    elapsed = time.perf_counter() - start
    assert out.shape == states.shape
    assert elapsed < 3.0  # target < 1 s (design.md); generous bound for slow CI machines
    one = transform_states(states[12345], epochs[12345], Frame.GCRF, Frame.ITRF)
    assert np.abs(out[12345] - one).max() < 1e-6


def test_epoch_array_types_accepted() -> None:
    arr = EpochArray.from_epochs([Epoch.from_iso("2020-01-01"), Epoch.from_iso("2020-01-02")])
    out = transform_states(np.zeros((2, 6)) + [7e6, 0, 0, 0, 7e3, 0], arr, Frame.GCRF, Frame.TEME)
    assert out.shape == (2, 6)
