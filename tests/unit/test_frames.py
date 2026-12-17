import warnings
from collections.abc import Callable
from itertools import permutations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ratakit import (
    DataContext,
    DataError,
    Epoch,
    EpochArray,
    Frame,
    FrameError,
    LocalFrame,
    RatakitWarning,
    TimeError,
    transform_states,
)
from ratakit.frames import from_local, local_rotation, rotation, to_local

EPOCH = Epoch.from_iso("2022-08-15T10:20:30.5")
STATE = np.array([6.8e6, 1.2e6, 2.1e6, -1.1e3, 6.9e3, 2.2e3])
ALL_FRAMES = list(Frame)


def test_identity_and_shapes() -> None:
    out = transform_states(STATE, EPOCH, Frame.GCRF, Frame.GCRF)
    assert out.shape == (6,)
    np.testing.assert_array_equal(out, STATE)
    many = transform_states(np.tile(STATE, (4, 1)), EPOCH, Frame.GCRF, Frame.ITRF)
    assert many.shape == (4, 6)
    assert np.allclose(many, many[0])
    arr = Epoch.range(EPOCH, duration_s=30.0, step_s=10.0)
    assert transform_states(STATE, arr, Frame.GCRF, Frame.TEME).shape == (4, 6)
    assert transform_states(np.tile(STATE, (4, 1)), arr, Frame.GCRF, Frame.TOD).shape == (4, 6)


def test_shape_and_type_errors() -> None:
    arr = Epoch.range(EPOCH, duration_s=30.0, step_s=10.0)
    with pytest.raises(FrameError):
        transform_states(np.zeros(5), EPOCH, Frame.GCRF, Frame.ITRF)
    with pytest.raises(FrameError):
        transform_states(np.zeros((3, 6)), arr, Frame.GCRF, Frame.ITRF)
    with pytest.raises(FrameError):
        transform_states(STATE, "2020-01-01", Frame.GCRF, Frame.ITRF)  # type: ignore[arg-type]


def test_rotations_are_proper_orthogonal() -> None:
    for a, b in permutations(ALL_FRAMES, 2):
        rot, _ = rotation(a, b, EPOCH)
        np.testing.assert_allclose(rot[0] @ rot[0].T, np.eye(3), atol=1e-14)
        assert np.linalg.det(rot[0]) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize(("a", "b"), list(permutations(ALL_FRAMES, 2)))
def test_round_trip_every_frame_pair(a: Frame, b: Frame) -> None:
    there = transform_states(STATE, EPOCH, a, b)
    back = transform_states(there, EPOCH, b, a)
    assert np.abs(back[:3] - STATE[:3]).max() < 1e-6  # metres
    assert np.abs(back[3:] - STATE[3:]).max() < 1e-9  # m/s


@given(
    st.lists(st.floats(-5e7, 5e7), min_size=3, max_size=3),
    st.lists(st.floats(-1e4, 1e4), min_size=3, max_size=3),
    st.sampled_from(list(permutations(ALL_FRAMES, 2))),
    st.integers(-9000, 9000),
)
@settings(max_examples=60, deadline=None)
def test_inverse_transform_is_identity_property(
    r: list[float], v: list[float], pair: tuple[Frame, Frame], day: int
) -> None:
    epoch = Epoch(day, 1234.5)
    state = np.array(r + v)
    there = transform_states(state, epoch, pair[0], pair[1])
    back = transform_states(there, epoch, pair[1], pair[0])
    assert np.abs(back[:3] - state[:3]).max() < 1e-6
    assert np.abs(back[3:] - state[3:]).max() < 1e-9


def test_composition_matches_direct() -> None:
    direct = transform_states(STATE, EPOCH, Frame.TEME, Frame.ITRF)
    via = transform_states(
        transform_states(STATE, EPOCH, Frame.TEME, Frame.GCRF), EPOCH, Frame.GCRF, Frame.ITRF
    )
    np.testing.assert_allclose(via, direct, atol=1e-6)


def test_velocity_includes_earth_rotation() -> None:
    # A point fixed on the Earth's surface has (almost) zero ITRF velocity, so its GCRF
    # velocity is omega x r with |omega| about 7.292e-5 rad/s.
    ctx = DataContext.bundled()
    ground = np.array([6378137.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gcrf = transform_states(ground, EPOCH, Frame.ITRF, Frame.GCRF, ctx)
    speed = np.linalg.norm(gcrf[3:])
    cos_lat = np.linalg.norm(gcrf[:2]) / np.linalg.norm(gcrf[:3])
    assert speed == pytest.approx(7.2921e-5 * 6378137.0 * cos_lat, rel=1e-3)
    back = transform_states(gcrf, EPOCH, Frame.GCRF, Frame.ITRF, ctx)
    assert np.abs(back[3:]).max() < 1e-9


@pytest.mark.parametrize("frame", [Frame.ITRF, Frame.MOD, Frame.TOD, Frame.TEME])
def test_rate_matches_finite_difference(frame: Frame) -> None:
    step = 5.0
    _, rate = rotation(Frame.GCRF, frame, EPOCH)
    plus, _ = rotation(Frame.GCRF, frame, EPOCH + step)
    minus, _ = rotation(Frame.GCRF, frame, EPOCH - step)
    fd = (plus[0] - minus[0]) / (2 * step)
    assert np.abs(rate[0] - fd).max() < 1e-3 * max(np.abs(fd).max(), 1e-14) + 1e-16


def test_inertial_frames_have_small_rates() -> None:
    _, rate = rotation(Frame.GCRF, Frame.EME2000, EPOCH)
    assert not rate.any()
    _, rate = rotation(Frame.GCRF, Frame.TOD, EPOCH)
    assert np.abs(rate).max() < 1e-10  # precession and nutation are slow (about 2e-11 rad/s)


def test_eme2000_is_a_small_constant_bias() -> None:
    rot, _ = rotation(Frame.GCRF, Frame.EME2000, EPOCH)
    # IAU 2006 bias: dalpha0 = -14.6 mas (7.08e-8 rad), xi0 = -16.6 mas (8.06e-8 rad).
    assert rot[0][0, 1] == pytest.approx(-7.078e-8, rel=1e-3)
    assert rot[0][0, 2] == pytest.approx(8.056e-8, rel=1e-3)


def test_lod_changes_the_earth_rotation_rate(make_context: Callable[..., DataContext]) -> None:
    _, base = rotation(Frame.GCRF, Frame.ITRF, EPOCH, make_context())
    _, long_day = rotation(Frame.GCRF, Frame.ITRF, EPOCH, make_context(lod=2.0))
    ratio = np.abs(long_day[0]).max() / np.abs(base[0]).max()
    assert ratio == pytest.approx(1.0 - 2e-3 / 86400.0, abs=1e-9)


def test_itrf_requires_utc_and_eop_coverage() -> None:
    far = Epoch.from_iso("2040-01-01", allow_extrapolation=True)
    with pytest.raises(TimeError):
        rotation(Frame.GCRF, Frame.ITRF, far)
    with pytest.warns(RatakitWarning, match="beyond"):
        rotation(Frame.GCRF, Frame.ITRF, far, allow_extrapolation=True)
    with pytest.raises(DataError):
        rotation(Frame.GCRF, Frame.ITRF, Epoch.from_iso("1972-06-01"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rotation(Frame.GCRF, Frame.TEME, far)  # classical frames need no EOP


def test_leap_second_instants_have_continuous_ut1() -> None:
    ctx = DataContext.bundled()
    times = ["2016-12-31T23:59:59.5", "2016-12-31T23:59:60.5", "2017-01-01T00:00:00.5"]
    mats = [rotation(Frame.GCRF, Frame.ITRF, Epoch.from_iso(s), ctx)[0] for s in times]
    # Consecutive instants are exactly 1 SI second apart, so the Earth turns 7.29e-5 rad
    # between them (largest matrix element changes by 5e-5 .. 7.3e-5). A UT1 error of one
    # second would give a change near 0 or 1.5e-4.
    for a, b in zip(mats, mats[1:], strict=False):
        assert 4.5e-5 < np.abs(a - b).max() < 7.4e-5


def test_epoch_array_broadcast_rules() -> None:
    arr = EpochArray.from_epochs([EPOCH, EPOCH + 60.0])
    rot, rate = rotation(Frame.GCRF, Frame.ITRF, arr)
    assert rot.shape == rate.shape == (2, 3, 3)


# ---- local frames ----------------------------------------------------------------
CIRC_R = 7.0e6
CIRC_N = np.sqrt(3.986004415e14 / CIRC_R**3)
CIRC = np.array([CIRC_R, 0.0, 0.0, 0.0, CIRC_N * CIRC_R, 0.0])


@pytest.mark.parametrize("frame", [LocalFrame.RTN, LocalFrame.TNW, LocalFrame.LVLH])
def test_local_rotation_is_right_handed(frame: LocalFrame) -> None:
    ref = np.array([6.8e6, 1.2e6, 2.1e6, -1.1e3, 6.9e3, 2.2e3])
    rot, _ = local_rotation(frame, ref)
    np.testing.assert_allclose(rot[0] @ rot[0].T, np.eye(3), atol=1e-14)
    assert np.linalg.det(rot[0]) == pytest.approx(1.0)


def test_rtn_axes_on_circular_orbit() -> None:
    rot, omega = local_rotation(LocalFrame.RTN, CIRC)
    np.testing.assert_allclose(rot[0], np.eye(3), atol=1e-15)
    np.testing.assert_allclose(omega[0], [0, 0, CIRC_N], rtol=1e-9)
    assert LocalFrame.QSW is LocalFrame.RTN


def test_lvlh_and_tnw_axes_on_circular_orbit() -> None:
    rot, _ = local_rotation(LocalFrame.LVLH, CIRC)
    np.testing.assert_allclose(rot[0], [[0, 1, 0], [0, 0, -1], [-1, 0, 0]], atol=1e-15)
    rot, omega = local_rotation(LocalFrame.TNW, CIRC)
    np.testing.assert_allclose(rot[0], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-15)
    np.testing.assert_allclose(omega[0], [0, 0, CIRC_N], rtol=1e-9)


@pytest.mark.parametrize("frame", [LocalFrame.RTN, LocalFrame.TNW, LocalFrame.LVLH])
def test_point_fixed_in_local_frame_has_zero_relative_velocity(frame: LocalFrame) -> None:
    rot, omega = local_rotation(frame, CIRC)
    offset_local = np.array([10.0, 250.0, -40.0])
    dr = rot[0].T @ offset_local
    state = CIRC.copy()
    state[:3] += dr
    state[3:] += np.cross(omega[0], dr)
    rel = to_local(frame, CIRC, state)
    np.testing.assert_allclose(rel[:3], offset_local, atol=1e-9)
    np.testing.assert_allclose(rel[3:], 0.0, atol=1e-9)


@pytest.mark.parametrize("frame", [LocalFrame.RTN, LocalFrame.TNW, LocalFrame.LVLH])
def test_local_round_trip_and_batches(frame: LocalFrame) -> None:
    ref = np.array([6.8e6, 1.2e6, 2.1e6, -1.1e3, 6.9e3, 2.2e3])
    other = ref + np.array([120.0, -80.0, 300.0, 0.1, -0.2, 0.05])
    rel = to_local(frame, ref, other)
    np.testing.assert_allclose(from_local(frame, ref, rel), other, atol=1e-9)
    batch = to_local(frame, np.tile(ref, (3, 1)), np.tile(other, (3, 1)))
    assert batch.shape == (3, 6)
    np.testing.assert_allclose(batch[1], rel)
    np.testing.assert_allclose(from_local(frame, np.tile(ref, (3, 1)), batch)[2], other, atol=1e-9)


def test_local_frame_errors() -> None:
    with pytest.raises(FrameError):
        local_rotation(LocalFrame.RTN, np.zeros(6))
    with pytest.raises(FrameError):
        local_rotation(LocalFrame.TNW, [7e6, 0, 0, 7e3, 0, 0])  # radial: no angular momentum
    with pytest.raises(FrameError):
        local_rotation(LocalFrame.RTN, np.zeros(5))
    with pytest.raises(FrameError):
        local_rotation("RTN", CIRC)  # type: ignore[arg-type]
