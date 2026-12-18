import time

import numpy as np
import pytest

from ratakit import (
    AnomalyType,
    Drag,
    Epoch,
    EpochArray,
    Frame,
    HarmonicGravity,
    Keplerian,
    KeplerPropagator,
    NumericalPropagator,
    PointMassGravity,
    PropagationError,
    SolarRadiationPressure,
    State,
    StateArray,
    transform_states,
)

EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
LEO = Keplerian(6.9e6, 0.001, 1.7, 0.7, 1.6, 0.0, AnomalyType.MEAN, EPOCH, Frame.GCRF).to_state()


def test_point_mass_matches_the_keplerian_solution() -> None:
    epochs = Epoch.range(EPOCH, duration_s=86400.0, step_s=3600.0)
    numerical = NumericalPropagator(LEO, [PointMassGravity()]).propagate(epochs)
    analytic = KeplerPropagator(LEO).propagate(epochs)
    assert np.linalg.norm(numerical.pv[:, :3] - analytic.pv[:, :3], axis=1).max() < 1e-3
    # RK45 is only 5th order: about 2 m after a day at rtol 1e-10.
    rk45 = NumericalPropagator(LEO, [PointMassGravity()], integrator="RK45", rtol=1e-10, atol=1e-4)
    assert np.linalg.norm(rk45.propagate(epochs).pv[:, :3] - analytic.pv[:, :3], axis=1).max() < 5.0


def test_dense_output_matches_integration_ending_at_each_epoch() -> None:
    prop = NumericalPropagator(LEO, [HarmonicGravity(8, 8)])
    epochs = Epoch.range(EPOCH, duration_s=6 * 3600.0, step_s=600.0)
    together = prop.propagate(epochs)
    for i in (5, 20, 36):
        alone = prop.propagate(epochs[i])
        assert np.linalg.norm(together.pv[i, :3] - alone.pv[:3]) < 1e-3


def test_backward_mixed_and_unsorted_epochs_keep_the_requested_order() -> None:
    prop = NumericalPropagator(LEO, [HarmonicGravity(4, 4)])
    offsets = [3600.0, -1800.0, 0.0, 600.0, -7200.0]
    epochs = EpochArray.from_epochs([EPOCH + dt for dt in offsets])
    states = prop.propagate(epochs)
    assert [round(s, 3) for s in states.epochs.seconds_since(EPOCH)] == offsets
    np.testing.assert_allclose(states.pv[2], LEO.pv, atol=1e-9)
    back = NumericalPropagator(states[4], [HarmonicGravity(4, 4)]).propagate(EPOCH)  # type: ignore[arg-type]
    assert np.linalg.norm(back.pv[:3] - LEO.pv[:3]) < 1e-3


def test_output_frames_and_non_gcrf_initial_state() -> None:
    prop = NumericalPropagator(LEO, [HarmonicGravity(4, 4)])
    epochs = Epoch.range(EPOCH, duration_s=3600.0, step_s=1200.0)
    gcrf = prop.propagate(epochs)
    itrf = prop.propagate(epochs, Frame.ITRF)
    assert itrf.frame is Frame.ITRF
    np.testing.assert_allclose(
        itrf.pv, transform_states(gcrf.pv, epochs, Frame.GCRF, Frame.ITRF), atol=1e-6
    )
    teme_state = LEO.to_frame(Frame.TEME)
    from_teme = NumericalPropagator(teme_state, [HarmonicGravity(4, 4)])
    assert from_teme.initial_state is teme_state
    out = from_teme.propagate(epochs)
    assert out.frame is Frame.TEME
    np.testing.assert_allclose(out.to_frame(Frame.GCRF).pv, gcrf.pv, atol=1e-5)
    single = prop.propagate(EPOCH + 600.0)
    assert isinstance(single, State) and single.epoch == EPOCH + 600.0


def _decaying() -> NumericalPropagator:
    low = Keplerian(
        6.378137e6 + 140e3, 0.0, 0.5, 0.0, 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF
    )
    forces = [HarmonicGravity(2, 0), Drag(area_m2=10.0, cd=2.2, mass_kg=1.0, model="exponential")]
    return NumericalPropagator(low.to_state(), forces)


def test_stop_altitude_returns_states_up_to_the_stop_and_the_reason() -> None:
    epochs = Epoch.range(EPOCH, duration_s=7200.0, step_s=60.0)
    result = _decaying().run(epochs)
    assert result.stopped_early
    assert result.stop_reason == "altitude fell below 100 km"
    assert result.stop_epoch is not None and EPOCH < result.stop_epoch < EPOCH + 7200.0
    assert isinstance(result.states, StateArray)
    reached = result.states.epochs.seconds_since(EPOCH)
    assert 0 < len(result.states) < len(epochs)
    assert reached.max() <= (result.stop_epoch - EPOCH).total_seconds()
    with pytest.raises(PropagationError, match="stopped early: altitude fell below 100 km"):
        _decaying().propagate(epochs)
    nothing = _decaying().run(EpochArray.from_epochs([EPOCH + 7200.0]))
    assert nothing.states is None and nothing.stopped_early


def test_without_a_stop_altitude_the_run_completes() -> None:
    state = Keplerian(
        6.9e6, 0.0, 0.5, 0.0, 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF
    ).to_state()
    result = NumericalPropagator(state, [PointMassGravity()], stop_altitude_m=None).run(
        EPOCH + 600.0
    )
    assert not result.stopped_early and result.stop_reason is None and result.stop_epoch is None


@pytest.mark.parametrize(
    "kwargs",
    [{"integrator": "RK4"}, {"rtol": 0.0}, {"atol": -1.0}, {"max_step_s": 0.0}, {"forces": []}],
)
def test_option_validation(kwargs: dict[str, object]) -> None:
    options: dict[str, object] = {"forces": [PointMassGravity()]}
    options.update(kwargs)
    with pytest.raises(PropagationError):
        NumericalPropagator(LEO, **options)  # type: ignore[arg-type]


def test_shadow_crossings_do_not_depend_on_the_step_size() -> None:
    # The SRP acceleration has kinks at the umbra and penumbra boundaries. The propagator restarts
    # exactly there, so the result must not change with the maximum step.
    forces = [HarmonicGravity(4, 4), SolarRadiationPressure(area_m2=2.0, cr=1.5, mass_kg=10.0)]
    target = EPOCH + 86400.0
    coarse = NumericalPropagator(LEO, forces, max_step_s=300.0).propagate(target)
    fine = NumericalPropagator(LEO, forces, max_step_s=40.0).propagate(target)
    assert np.linalg.norm(coarse.pv[:3] - fine.pv[:3]) < 0.01


def test_one_day_leo_with_20x20_gravity_is_fast() -> None:
    # Requirement 10.5: under 5 s (about 1 s measured).
    epochs = Epoch.range(EPOCH, duration_s=86400.0, step_s=60.0)
    start = time.perf_counter()
    states = NumericalPropagator(LEO, [HarmonicGravity(20, 20)]).propagate(epochs)
    assert time.perf_counter() - start < 5.0
    assert len(states) == 1441
