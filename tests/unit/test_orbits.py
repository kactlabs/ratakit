import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from ratakit import (
    EARTH,
    AnomalyType,
    Circular,
    Epoch,
    EpochArray,
    Equinoctial,
    Frame,
    Keplerian,
    OrbitError,
    State,
    StateArray,
)
from ratakit._impl import kepler_solver as ks

EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
GM = EARTH.gm_m3s2
ALL_TYPES = list(AnomalyType)


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def _kep(**over: float) -> Keplerian:
    base: dict[str, float] = {
        "a_m": 7.1e6,
        "e": 0.12,
        "i_rad": 0.9,
        "raan_rad": 1.1,
        "argp_rad": 2.0,
        "anomaly_rad": 0.7,
    }
    base.update(over)
    return Keplerian(
        base["a_m"], base["e"], base["i_rad"], base["raan_rad"], base["argp_rad"],
        base["anomaly_rad"], AnomalyType.MEAN, EPOCH, Frame.GCRF,
    )  # fmt: skip


# ---- Kepler solver ---------------------------------------------------------------
def test_kepler_equation_vallado_example_2_1(record_validation: Callable[..., None]) -> None:
    # Vallado 4th ed. Example 2-1: M = 235.4 deg, e = 0.4 -> E = 220.512074767522 deg.
    ea = ks.mean_to_eccentric(math.radians(235.4), 0.4)
    error = abs(math.degrees(float(ea)) - 220.512074767522)
    record_validation(
        "Orbit elements", "Kepler's equation", "Vallado, Example 2-1", "M = 235.4 deg, e = 0.4",
        1e-11, error, "deg",
    )  # fmt: skip
    assert error < 1e-11


def test_cartesian_to_keplerian_vallado_example_2_5(record_validation: Callable[..., None]) -> None:
    # Vallado 4th ed. Example 2-5 (inputs are rounded to 6 digits in the book).
    pv = np.array([6524.834, 6862.875, 6448.296, 4.901327, 5.533756, -1.976341]) * 1e3
    a, e, i, raan, argp, nu = (float(x) for x in ks.cartesian_to_keplerian(pv, 3.986004418e14))
    record_validation(
        "Orbit elements", "State to Keplerian elements (semi-major axis)", "Vallado, Example 2-5",
        "book inputs rounded to 6 digits", 10.0, abs(a / 1e3 - 36127.343) * 1e3, "m",
    )  # fmt: skip
    assert a / 1e3 == pytest.approx(36127.343, abs=0.01)
    assert e == pytest.approx(0.832853, abs=1e-6)
    assert math.degrees(i) == pytest.approx(87.870, abs=2e-3)
    assert math.degrees(raan) == pytest.approx(227.89, abs=1e-2)
    assert math.degrees(argp) == pytest.approx(53.38, abs=1e-2)
    assert math.degrees(nu) == pytest.approx(92.335, abs=1e-3)


def test_kepler_solver_converges_near_parabolic_limit() -> None:
    m = np.linspace(0.0, 2 * np.pi, 5001)
    for e in (0.0, 0.5, 0.9, 0.99, 0.9999):
        ea = ks.mean_to_eccentric(m, e)
        resid = np.mod(ea - e * np.sin(ea) - m + np.pi, 2 * np.pi) - np.pi
        assert np.abs(resid).max() < 1e-13


def test_kepler_solver_converges_near_periapsis_of_nearly_parabolic_orbits() -> None:
    # Regression: near E = 0 with e -> 1 the derivative 1 - e cos E is tiny and rounding noise
    # in the residual used to prevent convergence (found by the round-trip property test).
    m = np.linspace(-1e-3, 1e-3, 20001)
    for e in (0.989, 0.9999, 0.999999):
        ea = ks.mean_to_eccentric(m, e)
        resid = np.mod(ea - e * np.sin(ea) - m + np.pi, 2 * np.pi) - np.pi
        assert np.abs(resid).max() < 1e-13
    k = Keplerian(6.6e6, 0.989, 1.0, 0.0, 0.0, 1.71875, AnomalyType.TRUE, EPOCH, Frame.GCRF)
    mean = k.with_anomaly_type(AnomalyType.MEAN)
    back = mean.to_state().to_keplerian(AnomalyType.MEAN)
    assert _angle_diff(back.anomaly_rad, mean.anomaly_rad) < 1e-11


def test_solver_rejects_non_elliptic() -> None:
    for bad in (1.0, 1.2, -0.1, float("nan")):
        with pytest.raises(OrbitError):
            ks.mean_to_eccentric(1.0, bad)
    with pytest.raises(OrbitError):
        ks.keplerian_to_cartesian(-7e6, 0.1, 0.5, 0.0, 0.0, 0.0, GM)
    with pytest.raises(OrbitError):
        ks.cartesian_to_keplerian([7e6, 0, 0, 0, 12e3, 0], GM)  # escape speed: hyperbolic
    with pytest.raises(OrbitError):
        ks.cartesian_to_keplerian([7e6, 0, 0, 7e3, 0, 0], GM)  # radial: zero angular momentum
    with pytest.raises(OrbitError):
        ks.cartesian_to_keplerian([1.0, 2.0], GM)


# ---- Property tests (task 5.3): round trips to 1e-12 for e < 0.99 --------------------
elliptic = st.tuples(
    st.floats(6.6e6, 5e7),  # a
    st.floats(0.0, 0.989),  # e
    st.floats(0.0, math.pi),  # i
    st.floats(0.0, 2 * math.pi),
    st.floats(0.0, 2 * math.pi),
    st.floats(0.0, 2 * math.pi),
)


@given(el=elliptic)
@settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_state_round_trip_is_exact_for_any_orbit(
    el: tuple[float, ...], record_validation: Callable[..., None]
) -> None:
    """state -> elements -> state reproduces the state (also at singular e and i)."""
    state = State(EPOCH, Frame.GCRF, ks.keplerian_to_cartesian(*el, GM))
    back = state.to_keplerian().to_state()
    scale_r, scale_v = np.linalg.norm(state.position_m), np.linalg.norm(state.velocity_mps)
    error = float(np.linalg.norm(back.position_m - state.position_m) / scale_r)
    record_validation(
        "Orbit elements", "State to elements to state round trip", "property test",
        "300 random orbits, e < 0.99, all inclinations", 1e-12, error, "relative position",
    )  # fmt: skip
    assert error < 1e-12
    assert np.linalg.norm(back.velocity_mps - state.velocity_mps) / scale_v < 1e-12


@given(
    st.tuples(
        st.floats(6.6e6, 5e7),
        st.floats(0.01, 0.989),
        st.floats(0.01, math.pi - 0.01),
        st.floats(0.0, 2 * math.pi),
        st.floats(0.0, 2 * math.pi),
        st.floats(0.0, 2 * math.pi),
    ),
    st.sampled_from(ALL_TYPES),
)
@settings(max_examples=300, deadline=None)
def test_elements_round_trip_through_cartesian(el: tuple[float, ...], kind: AnomalyType) -> None:
    """elements -> state -> elements recovers every element (well-conditioned orbits)."""
    k = Keplerian(*el[:5], el[5], AnomalyType.TRUE, EPOCH, Frame.GCRF).with_anomaly_type(kind)
    back = k.to_state().to_keplerian(kind)
    assert abs(back.a_m - k.a_m) / k.a_m < 1e-12
    assert abs(back.e - k.e) < 1e-12
    assert abs(back.i_rad - k.i_rad) < 1e-12
    for field in ("raan_rad", "argp_rad", "anomaly_rad"):
        assert _angle_diff(getattr(back, field), getattr(k, field)) < 1e-11


@given(elliptic, st.sampled_from(ALL_TYPES), st.sampled_from(ALL_TYPES))
@settings(max_examples=200, deadline=None)
def test_anomaly_type_conversions_are_consistent(
    el: tuple[float, ...], src: AnomalyType, dst: AnomalyType
) -> None:
    k = Keplerian(*el[:5], el[5], src, EPOCH, Frame.GCRF)
    there = k.with_anomaly_type(dst)
    assert _angle_diff(there.with_anomaly_type(src).anomaly_rad, k.anomaly_rad) < 1e-9
    # The same orbit position regardless of how the anomaly is written
    ref, other = k.to_state(), there.to_state()
    assert np.linalg.norm(ref.pv[:3] - other.pv[:3]) < 1e-9 * np.linalg.norm(ref.pv[:3])
    assert np.linalg.norm(ref.pv[3:] - other.pv[3:]) < 1e-9 * np.linalg.norm(ref.pv[3:])


@given(elliptic, st.sampled_from(ALL_TYPES))
@settings(max_examples=200, deadline=None)
def test_equinoctial_and_circular_round_trips(el: tuple[float, ...], kind: AnomalyType) -> None:
    k = Keplerian(*el[:5], el[5], kind, EPOCH, Frame.GCRF)
    assume(k.i_rad < math.pi - 1e-3)  # equinoctial elements are ill-conditioned near i = pi
    ref = k.to_state()
    for converted in (Equinoctial.from_keplerian(k), Circular.from_keplerian(k)):
        state = converted.to_state()
        assert (
            np.linalg.norm(state.position_m - ref.position_m) / np.linalg.norm(ref.position_m)
            < 1e-9
        )
        assert (
            np.linalg.norm(state.velocity_mps - ref.velocity_mps) / np.linalg.norm(ref.velocity_mps)
            < 1e-9
        )
    eq = Equinoctial.from_keplerian(k)
    assert eq.with_anomaly_type(AnomalyType.TRUE).anomaly_type is AnomalyType.TRUE
    assert (
        Circular.from_keplerian(k).with_anomaly_type(AnomalyType.MEAN).anomaly_type
        is AnomalyType.MEAN
    )


# ---- Singular cases (requirement 4.3) ----------------------------------------------
@pytest.mark.parametrize(
    ("e", "inc"), [(0.0, 0.5), (1e-14, 0.5), (0.1, 0.0), (0.1, math.pi), (0.0, 0.0), (0.0, math.pi)]
)
def test_singular_orbits_give_finite_elements_and_exact_states(e: float, inc: float) -> None:
    state = _kep(e=e, i_rad=inc).to_state()
    k = state.to_keplerian()
    for value in (k.a_m, k.e, k.i_rad, k.raan_rad, k.argp_rad, k.anomaly_rad):
        assert math.isfinite(value)
    back = k.to_state()
    assert np.abs(back.pv[:3] - state.pv[:3]).max() < 1e-12 * np.linalg.norm(state.pv[:3])
    assert np.abs(back.pv[3:] - state.pv[3:]).max() < 1e-12 * np.linalg.norm(state.pv[3:])
    if e < 1e-13:
        assert k.argp_rad == 0.0  # circular: anomaly is the argument of latitude
    if inc < 1e-13 or inc == math.pi:
        assert k.raan_rad == 0.0  # equatorial: angles measured from the x axis


# ---- Element-set conventions ---------------------------------------------------------
def test_derived_quantities() -> None:
    leo = Keplerian.from_km_deg(7000.0, 0.001, 51.6, 10.0, 20.0, 30.0, epoch=EPOCH)
    assert leo.a_m == 7.0e6
    assert leo.anomaly_type is AnomalyType.MEAN
    assert leo.period_s == pytest.approx(5828.5, abs=0.5)
    assert leo.mean_motion_rad_s == pytest.approx(2 * math.pi / leo.period_s)
    assert math.degrees(leo.i_rad) == pytest.approx(51.6)
    assert leo.mean_anomaly_rad == pytest.approx(math.radians(30.0))
    assert 0.0 <= leo.true_anomaly_rad < 2 * math.pi
    assert 0.0 <= leo.eccentric_anomaly_rad < 2 * math.pi


def test_angles_are_normalized() -> None:
    k = _kep(raan_rad=-0.5, argp_rad=7.0, anomaly_rad=-3.0)
    for angle in (k.raan_rad, k.argp_rad, k.anomaly_rad):
        assert 0.0 <= angle < 2 * math.pi
    assert k.raan_rad == pytest.approx(2 * math.pi - 0.5)


def test_equinoctial_definition() -> None:
    k = _kep()
    eq = Equinoctial.from_keplerian(k)
    assert math.hypot(eq.ex, eq.ey) == pytest.approx(k.e)
    assert math.atan2(eq.ey, eq.ex) == pytest.approx(k.argp_rad + k.raan_rad - 2 * math.pi * 0)
    assert math.hypot(eq.hx, eq.hy) == pytest.approx(math.tan(k.i_rad / 2))
    assert eq.longitude_rad == pytest.approx(
        (k.anomaly_rad + k.argp_rad + k.raan_rad) % (2 * math.pi)
    )
    back = eq.to_keplerian()
    assert (back.a_m, back.e) == pytest.approx((k.a_m, k.e))


def test_equinoctial_regular_for_circular_equatorial_orbit() -> None:
    k = _kep(e=0.0, i_rad=0.0)
    eq = Equinoctial.from_keplerian(k)
    assert (eq.ex, eq.ey, eq.hx, eq.hy) == (0.0, 0.0, 0.0, 0.0)
    assert np.abs(eq.to_state().pv - k.to_state().pv).max() < 1e-6


def test_circular_definition() -> None:
    k = _kep()
    c = Circular.from_keplerian(k)
    assert math.hypot(c.ex, c.ey) == pytest.approx(k.e)
    assert c.alpha_rad == pytest.approx((k.argp_rad + k.anomaly_rad) % (2 * math.pi))
    assert c.i_rad == k.i_rad


def test_equinoctial_rejects_retrograde_equatorial() -> None:
    with pytest.raises(OrbitError):
        Equinoctial.from_keplerian(_kep(i_rad=math.pi))


# ---- Validation -----------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"a_m": -1.0},
        {"a_m": float("nan")},
        {"e": 1.0},
        {"e": -0.1},
        {"i_rad": 4.0},
        {"i_rad": -0.1},
        {"raan_rad": float("inf")},
    ],
)
def test_keplerian_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(OrbitError):
        _kep(**kwargs)


def test_elements_require_inertial_frame_and_valid_gm() -> None:
    with pytest.raises(OrbitError, match="inertial"):
        Keplerian(7e6, 0.1, 0.5, 0, 0, 0, AnomalyType.TRUE, EPOCH, Frame.ITRF)
    with pytest.raises(OrbitError):
        Keplerian(7e6, 0.1, 0.5, 0, 0, 0, AnomalyType.TRUE, EPOCH, Frame.GCRF, gm_m3s2=-1.0)
    with pytest.raises(OrbitError):
        State(EPOCH, Frame.ITRF, [7e6, 0, 0, 0, 7e3, 0]).to_keplerian()
    with pytest.raises(OrbitError):
        Equinoctial(7e6, 2.0, 0.0, 0.0, 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF)
    with pytest.raises(OrbitError):
        Equinoctial(7e6, 0.0, 0.0, float("nan"), 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF)
    with pytest.raises(OrbitError):
        Circular(7e6, 0.0, 0.0, 4.0, 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF)
    with pytest.raises(OrbitError):
        Circular(7e6, float("nan"), 0.0, 1.0, 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF)


def test_orbit_objects_carry_epoch_frame_and_gm() -> None:
    for obj in (
        _kep(),
        Equinoctial.from_keplerian(_kep()),
        Circular.from_keplerian(_kep()),
        _kep().to_state(),
    ):
        assert obj.epoch == EPOCH
        assert obj.frame is Frame.GCRF
        assert obj.gm_m3s2 == EARTH.gm_m3s2


# ---- State / StateArray -----------------------------------------------------------------
def test_state_validation_and_immutability() -> None:
    s = State(EPOCH, Frame.GCRF, [7e6, 0, 0, 0, 7.5e3, 0])
    assert s.position_m.tolist() == [7e6, 0, 0]
    assert s.velocity_mps.tolist() == [0, 7.5e3, 0]
    with pytest.raises(ValueError, match="read-only"):
        s.pv[0] = 1.0
    for bad in ([1, 2, 3], [np.nan, 0, 0, 0, 0, 0]):
        with pytest.raises(OrbitError):
            State(EPOCH, Frame.GCRF, bad)
    with pytest.raises(OrbitError):
        State(EPOCH, Frame.GCRF, np.zeros(6), gm_m3s2=0.0)


def test_state_to_frame_round_trip() -> None:
    s = State(EPOCH, Frame.GCRF, [7e6, 1e5, 2e5, 10.0, 7.5e3, 100.0])
    back = s.to_frame(Frame.ITRF).to_frame(Frame.GCRF)
    assert back.frame is Frame.GCRF
    assert np.abs(back.pv - s.pv).max() < 1e-6
    assert s.to_frame(Frame.TEME).frame is Frame.TEME


def test_state_converts_to_each_element_set() -> None:
    s = _kep().to_state()
    assert isinstance(s.to_keplerian(), Keplerian)
    assert isinstance(s.to_equinoctial(), Equinoctial)
    assert isinstance(s.to_circular(AnomalyType.MEAN), Circular)


def test_state_array() -> None:
    epochs = Epoch.range(EPOCH, duration_s=20.0, step_s=10.0)
    pv = np.tile([7e6, 0, 0, 0, 7.5e3, 0], (3, 1))
    arr = StateArray(epochs, Frame.GCRF, pv)
    assert len(arr) == 3
    one = arr[1]
    assert isinstance(one, State) and one.epoch == epochs[1]
    sub = arr[:2]
    assert isinstance(sub, StateArray) and len(sub) == 2
    ecef = arr.to_frame(Frame.ITRF)
    assert ecef.frame is Frame.ITRF and ecef.pv.shape == (3, 6)
    with pytest.raises(OrbitError):
        StateArray(epochs, Frame.GCRF, pv[:2])
    with pytest.raises(OrbitError):
        StateArray(epochs, Frame.GCRF, np.full((3, 6), np.nan))
    with pytest.raises(OrbitError):
        StateArray(EpochArray.from_epochs([EPOCH]), Frame.GCRF, np.zeros((1, 6)), gm_m3s2=-1.0)
