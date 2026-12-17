import time

import numpy as np
import pytest

from ratakit import (
    Epoch,
    EpochArray,
    Frame,
    Sgp4Error,
    Sgp4Propagator,
    State,
    StateArray,
    Tle,
    propagate_tles,
    transform_states,
)

ISS1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
ISS2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
# Vallado test object 33333: SGP4 reports error 4 between roughly 25 and 30 minutes
HARD1 = "1 33333U 05037B   05333.02012661  .25992681  00000-0  24476-3 0  1534"
HARD2 = "2 33333  96.4736 157.9986 9950000 244.0492 110.6523  4.00004038 10708"

ISS = Tle.from_lines(ISS1, ISS2)
HARD = Tle.from_lines(HARD1, HARD2, verify_checksum=False)


def test_single_epoch_returns_state_in_teme() -> None:
    state = Sgp4Propagator(ISS).propagate(ISS.epoch + 600.0)
    assert isinstance(state, State)
    assert state.frame is Frame.TEME
    assert state.epoch == ISS.epoch + 600.0
    radius = np.linalg.norm(state.position_m)
    speed = np.linalg.norm(state.velocity_mps)
    assert 6.7e6 < radius < 6.85e6  # ISS altitude ~ 350-420 km in 2008
    assert 7.5e3 < speed < 7.8e3
    assert state.gm_m3s2 == pytest.approx(3.986008e14)  # WGS72 mu used by SGP4


def test_epoch_array_returns_state_array() -> None:
    epochs = Epoch.range(ISS.epoch, duration_s=5400.0, step_s=60.0)
    states = Sgp4Propagator(ISS).propagate(epochs)
    assert isinstance(states, StateArray)
    assert states.pv.shape == (91, 6)
    assert np.allclose(states.pv[0], Sgp4Propagator(ISS).propagate(ISS.epoch).pv)
    # The period is 91.6 min (5497 s): after 5400 s the satellite is about 97 s * 7.7 km/s short
    assert np.linalg.norm(states.pv[-1, :3] - states.pv[0, :3]) == pytest.approx(7.5e5, rel=0.1)


def test_frame_conversion_matches_transform_states() -> None:
    prop = Sgp4Propagator(ISS)
    epochs = Epoch.range(ISS.epoch, duration_s=3600.0, step_s=600.0)
    teme = prop.propagate(epochs)
    for frame in (Frame.GCRF, Frame.ITRF, Frame.TOD):
        direct = prop.propagate(epochs, frame)
        assert direct.frame is frame
        expected = transform_states(teme.pv, epochs, Frame.TEME, frame)
        np.testing.assert_allclose(direct.pv, expected, atol=1e-6)
    gcrf_one = prop.propagate(ISS.epoch + 600.0, Frame.GCRF)
    assert gcrf_one.frame is Frame.GCRF


def test_elapsed_time_is_si_seconds_across_a_leap_second() -> None:
    # A TLE epoch just before the 2016-12-31 leap second: one UTC day later is 86401 SI seconds.
    l1 = ISS1.replace("08264.51782528", "16366.50000000")
    tle = Tle.from_lines(l1[:68] + str(_checksum(l1[:68])), ISS2)
    assert tle.epoch.to_iso(digits=0) == "2016-12-31T12:00:00Z"
    target = Epoch.from_iso("2017-01-01T12:00:00")
    assert (target - tle.epoch).total_seconds() == 86401.0
    state = Sgp4Propagator(tle).propagate(target)
    reference = Sgp4Propagator(tle).propagate(tle.epoch + 86401.0)
    np.testing.assert_allclose(state.pv, reference.pv, atol=1e-9)
    naive = Sgp4Propagator(tle).propagate(tle.epoch + 86400.0)
    assert np.linalg.norm(naive.position_m - state.position_m) > 5e3  # 1 s is ~7.7 km


def _checksum(body: str) -> int:
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in body) % 10


def test_errors_are_typed_with_the_sgp4_code() -> None:
    epochs = EpochArray.from_epochs([HARD.epoch + m * 60.0 for m in (0.0, 5.0, 25.0, 30.0, 60.0)])
    with pytest.raises(Sgp4Error) as info:
        Sgp4Propagator(HARD).propagate(epochs)
    assert info.value.code == 4
    assert "2 of 5 epochs failed" in str(info.value)
    assert "semilatus rectum" in str(info.value)
    with pytest.raises(Sgp4Error) as single:
        Sgp4Propagator(HARD).propagate(HARD.epoch + 25.0 * 60.0)
    assert single.value.code == 4


def test_batch_marks_failed_rows_as_nan() -> None:
    minutes = (0.0, 5.0, 25.0, 30.0, 60.0)
    epochs = EpochArray.from_epochs([HARD.epoch + m * 60.0 for m in minutes])
    states, errors = propagate_tles([ISS, HARD], epochs)
    assert states.shape == (2, 5, 6) and errors.shape == (2, 5)
    assert errors[0].tolist() == [0] * 5
    assert errors[1].tolist() == [0, 0, 4, 4, 0]
    assert np.isnan(states[1, 2:4]).all()
    assert np.isfinite(states[1, [0, 1, 4]]).all() and np.isfinite(states[0]).all()


def test_batch_matches_single_propagation() -> None:
    epochs = Epoch.range(ISS.epoch, duration_s=7200.0, step_s=300.0)
    states, errors = propagate_tles([ISS, ISS], epochs)
    single = Sgp4Propagator(ISS).propagate(epochs).pv
    assert not errors.any()
    np.testing.assert_array_equal(states[0], single)
    np.testing.assert_array_equal(states[0], states[1])


def test_batch_accepts_single_epoch_and_converts_frames() -> None:
    states, errors = propagate_tles([ISS], ISS.epoch + 100.0, Frame.GCRF)
    assert states.shape == (1, 1, 6) and errors.shape == (1, 1)
    expected = Sgp4Propagator(ISS).propagate(ISS.epoch + 100.0, Frame.GCRF).pv
    np.testing.assert_allclose(states[0, 0], expected, atol=1e-6)


def test_batch_performance_1000_tles_1440_epochs() -> None:
    epochs = Epoch.range(ISS.epoch, duration_s=86340.0, step_s=60.0)
    assert len(epochs) == 1440
    start = time.perf_counter()
    states, errors = propagate_tles([ISS] * 1000, epochs)
    elapsed = time.perf_counter() - start
    assert states.shape == (1000, 1440, 6) and not errors.any()
    assert elapsed < 3.0  # requirement 10.4 (about 0.3 s measured)


def test_gravity_models_and_modes() -> None:
    t = ISS.epoch + 86400.0
    base = Sgp4Propagator(ISS).propagate(t)
    wgs84 = Sgp4Propagator(ISS, gravity="wgs84").propagate(t)
    old = Sgp4Propagator(ISS, gravity="wgs72old").propagate(t)
    improved = Sgp4Propagator(ISS, operation_mode="improved").propagate(t)
    assert 0.0 < np.linalg.norm(wgs84.position_m - base.position_m) < 2e4
    assert np.linalg.norm(old.position_m - base.position_m) < 1e3
    assert np.linalg.norm(improved.position_m - base.position_m) < 1e-3  # same for this orbit
    assert Sgp4Propagator(ISS).tle is ISS


def test_unknown_gravity_or_mode_raises() -> None:
    with pytest.raises(Sgp4Error, match="gravity"):
        Sgp4Propagator(ISS, gravity="wgs99")
    with pytest.raises(Sgp4Error, match="operation mode"):
        Sgp4Propagator(ISS, operation_mode="fast")
    with pytest.raises(Sgp4Error, match="TLE 0 \\(satellite 25544\\)"):
        propagate_tles([ISS, ISS], ISS.epoch, gravity="nope")


def test_deep_space_orbit_uses_sdp4() -> None:
    geo1 = "1 33335U 05008A   06176.46683397 -.00000205  00000-0  10000-3 0  2190"
    geo2 = "2 33335   0.0019 286.9433 0000004  13.7918  55.6504  1.00270176  4891"
    geo = Tle.from_lines(geo1, geo2, verify_checksum=False)
    state = Sgp4Propagator(geo).propagate(geo.epoch + 6 * 3600.0)
    assert np.linalg.norm(state.position_m) == pytest.approx(4.2164e7, rel=1e-3)
