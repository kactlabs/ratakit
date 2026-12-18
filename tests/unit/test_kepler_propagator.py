import math
import time
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ratakit import (
    AnomalyType,
    Circular,
    Epoch,
    Equinoctial,
    Frame,
    Keplerian,
    KeplerPropagator,
    PropagationError,
    State,
    StateArray,
    transform_states,
)
from ratakit._impl import kepler_solver as ks

EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
GM = 3.986004415e14


def _elliptic(a: float = 7.2e6, e: float = 0.05, anomaly: float = 0.8) -> Keplerian:
    return Keplerian(a, e, 0.9, 1.1, 2.0, anomaly, AnomalyType.MEAN, EPOCH, Frame.GCRF)


# ---- Stumpff functions --------------------------------------------------------------------
def test_stumpff_values_and_continuity() -> None:
    c2, c3 = ks.stumpff(0.0)
    assert (float(c2), float(c3)) == (0.5, 1.0 / 6.0)
    for psi in (0.25, 2.5, 30.0):
        c2, c3 = ks.stumpff(psi)
        root = math.sqrt(psi)
        assert float(c2) == pytest.approx((1 - math.cos(root)) / psi, rel=1e-12)
        assert float(c3) == pytest.approx((root - math.sin(root)) / root**3, rel=1e-12)
    for psi in (-0.25, -2.5, -30.0):
        c2, c3 = ks.stumpff(psi)
        root = math.sqrt(-psi)
        assert float(c2) == pytest.approx((math.cosh(root) - 1) / -psi, rel=1e-12)
        assert float(c3) == pytest.approx((math.sinh(root) - root) / root**3, rel=1e-12)
    # series and closed form agree at the switch-over |psi| = 1
    below, above = ks.stumpff(np.array([1 - 1e-12, 1 + 1e-12]))
    assert below[0] == pytest.approx(below[1], rel=1e-10)
    below, above = ks.stumpff(np.array([-1 + 1e-12, -1 - 1e-12]))
    assert below[0] == pytest.approx(below[1], rel=1e-10)


# ---- Basic behaviour ----------------------------------------------------------------------
def test_zero_elapsed_time_returns_the_initial_state() -> None:
    state = _elliptic().to_state()
    out = KeplerPropagator(state).propagate(EPOCH)
    assert isinstance(out, State) and out.epoch == EPOCH
    np.testing.assert_array_equal(out.pv, state.pv)


def test_epoch_array_gives_state_array_and_matches_scalar_calls() -> None:
    prop = KeplerPropagator(_elliptic())
    epochs = Epoch.range(EPOCH, duration_s=7200.0, step_s=600.0)
    states = prop.propagate(epochs)
    assert isinstance(states, StateArray) and states.pv.shape == (13, 6)
    for i in (0, 5, 12):
        np.testing.assert_allclose(states.pv[i], prop.propagate(epochs[i]).pv, rtol=0, atol=1e-8)


def test_backward_propagation_and_round_trip() -> None:
    prop = KeplerPropagator(_elliptic())
    ahead = prop.propagate(EPOCH + 86400.0)
    back = KeplerPropagator(ahead).propagate(EPOCH)
    assert np.abs(back.pv - prop.initial_state.pv).max() < 1e-6
    before = prop.propagate(EPOCH - 3600.0)
    assert before.epoch == EPOCH - 3600.0
    assert np.linalg.norm(before.position_m) > 6.0e6


def test_accepts_every_element_set_type() -> None:
    k = _elliptic()
    reference = KeplerPropagator(k.to_state()).propagate(EPOCH + 5000.0).pv
    for orbit in (k, Equinoctial.from_keplerian(k), Circular.from_keplerian(k)):
        np.testing.assert_allclose(
            KeplerPropagator(orbit).propagate(EPOCH + 5000.0).pv, reference, atol=1e-6
        )


def test_output_frames_and_gm() -> None:
    prop = KeplerPropagator(_elliptic())
    epochs = Epoch.range(EPOCH, duration_s=3600.0, step_s=1200.0)
    inertial = prop.propagate(epochs)
    assert inertial.frame is Frame.GCRF and inertial.gm_m3s2 == prop.initial_state.gm_m3s2
    itrf = prop.propagate(epochs, Frame.ITRF)
    assert itrf.frame is Frame.ITRF
    np.testing.assert_allclose(
        itrf.pv, transform_states(inertial.pv, epochs, Frame.GCRF, Frame.ITRF), atol=1e-6
    )
    single = prop.propagate(EPOCH + 600.0, Frame.TEME)
    assert single.frame is Frame.TEME


def test_non_inertial_initial_frame_is_rejected() -> None:
    state = State(EPOCH, Frame.ITRF, [7e6, 0, 0, 0, 7e3, 0])
    with pytest.raises(PropagationError, match="inertial"):
        KeplerPropagator(state)


def test_period_and_bound_flags() -> None:
    prop = KeplerPropagator(_elliptic(a=7.0e6, e=0.001))
    assert prop.period_s == pytest.approx(5828.5, abs=1.0)
    assert prop.is_bound
    q = 7.0e6
    parabola = State(EPOCH, Frame.GCRF, [q, 0, 0, 0, math.sqrt(2 * GM / q), 0], GM)
    hyperbola = State(EPOCH, Frame.GCRF, [q, 0, 0, 0, 1.2 * math.sqrt(2 * GM / q), 0], GM)
    for orbit in (parabola, hyperbola):
        assert math.isinf(KeplerPropagator(orbit).period_s)
        assert not KeplerPropagator(orbit).is_bound


def test_hyperbolic_escape_moves_away_monotonically() -> None:
    q = 7.0e6
    state = State(EPOCH, Frame.GCRF, [q, 0, 0, 0, 1.3 * math.sqrt(2 * GM / q), 0], GM)
    epochs = Epoch.range(EPOCH, duration_s=10 * 86400.0, step_s=86400.0)
    out = KeplerPropagator(state).propagate(epochs)
    radii = np.linalg.norm(out.pv[:, :3], axis=1)
    assert np.all(np.diff(radii) > 0)
    energy = 0.5 * state.pv[4] ** 2 - GM / q  # specific energy, positive on a hyperbola
    speed = np.linalg.norm(out.pv[:, 3:], axis=1)
    np.testing.assert_allclose(speed**2, 2.0 * (energy + GM / radii), rtol=1e-11)
    assert speed[-1] > math.sqrt(2.0 * energy)  # still decelerating toward the asymptotic speed


def test_performance_100k_epochs() -> None:
    prop = KeplerPropagator(_elliptic())
    epochs = Epoch.range(EPOCH, duration_s=86400.0 * 10, step_s=86400.0 * 10 / 100000)
    start = time.perf_counter()
    out = prop.propagate(epochs)
    elapsed = time.perf_counter() - start
    assert len(out) == len(epochs) > 100000
    assert elapsed < 2.0


# ---- Period closure (requirement 6.2) ------------------------------------------------------
elliptic_elements = st.tuples(
    st.floats(6.6e6, 5e7),
    st.floats(0.0, 0.99),
    st.floats(0.0, math.pi),
    st.floats(0.0, 2 * math.pi),
    st.floats(0.0, 2 * math.pi),
    st.floats(0.0, 2 * math.pi),
)


@given(el=elliptic_elements)
@settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_one_full_period_returns_to_the_initial_state_within_1e_6_m(
    el: tuple[float, ...], record_validation: Callable[..., None]
) -> None:
    k = Keplerian(*el, AnomalyType.TRUE, EPOCH, Frame.GCRF)
    prop = KeplerPropagator(k)
    final = prop.propagate(EPOCH + prop.period_s)
    initial = prop.initial_state
    error = float(np.linalg.norm(final.position_m - initial.position_m))
    record_validation(
        "Keplerian propagation", "One full period returns to the start", "property test",
        "300 random elliptic orbits, e < 0.99", 1e-6, error, "m",
    )  # fmt: skip
    assert error < 1e-6
    assert np.linalg.norm(final.velocity_mps - initial.velocity_mps) < 1e-9


def test_closure_with_the_period_from_the_elements_for_typical_orbits() -> None:
    # Keplerian.period_s comes from the nominal a, the propagator's from the state's own energy;
    # for ordinary (non-extreme) orbits the two agree well within the 1e-6 m requirement.
    for a, e in ((6.8e6, 0.001), (7.2e6, 0.02), (2.66e7, 0.7), (4.2164e7, 0.0003)):
        k = Keplerian(a, e, 0.9, 1.1, 2.0, 0.7, AnomalyType.MEAN, EPOCH, Frame.GCRF)
        prop = KeplerPropagator(k)
        final = prop.propagate(EPOCH + k.period_s)
        assert np.linalg.norm(final.position_m - prop.initial_state.position_m) < 1e-6


def test_accuracy_does_not_degrade_over_many_revolutions() -> None:
    prop = KeplerPropagator(_elliptic(a=7.0e6, e=0.01))
    revolutions = 1000
    final = prop.propagate(EPOCH + revolutions * prop.period_s)
    assert np.linalg.norm(final.position_m - prop.initial_state.position_m) < 1e-4


# ---- Errors ---------------------------------------------------------------------------------
def test_solver_input_validation() -> None:
    with pytest.raises(PropagationError, match="radius"):
        ks.propagate_universal([0.0, 0.0, 0.0], [0, 1, 0], 10.0, GM)
    with pytest.raises(PropagationError):
        ks.propagate_universal([7e6, 0, 0], [0, 7e3, 0], float("nan"), GM)


def test_extreme_hyperbolic_interval_raises_instead_of_returning_garbage() -> None:
    q = 7.0e6
    fast = [0.0, 3.0 * math.sqrt(2 * GM / q), 0.0]
    with pytest.raises(PropagationError):
        ks.propagate_universal([q, 0, 0], fast, 1e300, GM)
