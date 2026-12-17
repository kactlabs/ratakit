import numpy as np
import pytest

from ratakit import (
    EARTH,
    MOON,
    SUN,
    Body,
    Epoch,
    Frame,
    OrbitError,
    moon_position,
    sun_position,
    transform_states,
)
from ratakit.bodies import ASTRONOMICAL_UNIT_M


def test_body_constants() -> None:
    assert EARTH.eq_radius_m == 6378137.0
    assert EARTH.flattening == pytest.approx(1 / 298.257223563)
    assert EARTH.polar_radius_m == pytest.approx(6356752.314245, abs=1e-5)
    assert EARTH.gm_m3s2 == 3.986004415e14
    assert SUN.gm_m3s2 > 1e20 > MOON.gm_m3s2 > 1e12
    assert MOON.flattening == 0.0 and MOON.polar_radius_m == MOON.eq_radius_m


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gm_m3s2": 0.0},
        {"eq_radius_m": -1.0},
        {"flattening": 1.0},
        {"flattening": -0.1},
    ],
)
def test_body_validation(kwargs: dict[str, float]) -> None:
    base = {"name": "X", "gm_m3s2": 1.0, "eq_radius_m": 1.0, "flattening": 0.0}
    base.update(kwargs)
    with pytest.raises(OrbitError):
        Body(**base)  # type: ignore[arg-type]


def test_sun_position_basics() -> None:
    e = Epoch.from_iso("2024-03-20T03:06:00")  # near the March equinox
    r = sun_position(e, Frame.EME2000)
    assert r.shape == (3,)
    assert np.linalg.norm(r) == pytest.approx(ASTRONOMICAL_UNIT_M, rel=0.02)
    assert abs(r[2]) / np.linalg.norm(r) < 0.01  # on the equator at the equinox
    assert r[0] > 0  # toward the vernal equinox direction


def test_sun_distance_seasons() -> None:
    perihelion = np.linalg.norm(sun_position(Epoch.from_iso("2024-01-03T00:00:00")))
    aphelion = np.linalg.norm(sun_position(Epoch.from_iso("2024-07-05T00:00:00")))
    assert perihelion == pytest.approx(1.4710e11, rel=2e-3)
    assert aphelion == pytest.approx(1.5210e11, rel=2e-3)


def test_moon_distance_range() -> None:
    epochs = Epoch.range(Epoch.from_iso("2024-01-01"), duration_s=30 * 86400.0, step_s=6 * 3600.0)
    dist = np.linalg.norm(moon_position(epochs), axis=1)
    assert 3.56e8 < dist.min() < 3.70e8
    assert 4.00e8 < dist.max() < 4.07e8


def test_array_input_and_frames() -> None:
    epochs = Epoch.range(Epoch.from_iso("2024-05-01"), duration_s=3 * 86400.0, step_s=86400.0)
    gcrf = sun_position(epochs)
    assert gcrf.shape == (4, 3)
    single = sun_position(epochs[2])
    np.testing.assert_allclose(gcrf[2], single)
    for frame in (Frame.TEME, Frame.ITRF, Frame.TOD, Frame.MOD):
        out = moon_position(epochs, frame)
        assert np.linalg.norm(out, axis=1) == pytest.approx(
            np.linalg.norm(moon_position(epochs), axis=1), rel=1e-12
        )
    # The Earth-fixed Sun direction rotates once per day: 12 h apart it is roughly opposite in x-y.
    twelve = Epoch.range(Epoch.from_iso("2024-05-01"), duration_s=43200.0, step_s=43200.0)
    xy = sun_position(twelve, Frame.ITRF)[:, :2]
    assert np.dot(xy[0], xy[1]) < 0


def test_frame_consistency_with_transform_states() -> None:
    e = Epoch.from_iso("2021-09-09T09:09:09")
    direct = sun_position(e, Frame.TEME)
    via = transform_states(np.r_[sun_position(e), 0, 0, 0], e, Frame.GCRF, Frame.TEME)[:3]
    np.testing.assert_allclose(direct, via, atol=1e-3)  # EME2000/GCRF offset is ~20 mas = 15 km
