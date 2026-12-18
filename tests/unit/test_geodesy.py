import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ratakit import FrameError, Geodetic
from ratakit.geodesy import geodetic_to_itrf, itrf_to_geodetic

A = 6378137.0
B = A * (1 - 1 / 298.257223563)


def test_known_points() -> None:
    np.testing.assert_allclose(geodetic_to_itrf(0.0, 0.0, 0.0), [A, 0, 0], atol=1e-9)
    np.testing.assert_allclose(
        geodetic_to_itrf(0.0, math.pi / 2, 100.0), [0, A + 100, 0], atol=1e-8
    )
    np.testing.assert_allclose(geodetic_to_itrf(math.pi / 2, 0.0, 0.0), [0, 0, B], atol=1e-8)
    np.testing.assert_allclose(
        geodetic_to_itrf(-math.pi / 2, 1.0, 50.0), [0, 0, -(B + 50)], atol=1e-8
    )


def test_toronto_example() -> None:
    p = Geodetic.from_deg(43.65, -79.38, 76.0)
    lat, lon, h = itrf_to_geodetic(p.to_itrf())
    assert (math.degrees(float(lat)), math.degrees(float(lon)), float(h)) == pytest.approx(
        (43.65, -79.38, 76.0), abs=1e-9
    )
    assert p.lat_deg == pytest.approx(43.65)
    assert p.lon_deg == pytest.approx(-79.38)
    assert Geodetic.from_itrf(p.to_itrf()).h_m == pytest.approx(76.0, abs=1e-6)


@given(
    lat=st.floats(-math.pi / 2, math.pi / 2),
    lon=st.floats(-math.pi, math.pi),
    h=st.floats(-5e5, 5e7),
)
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_round_trip_better_than_0_1_mm(
    lat: float, lon: float, h: float, record_validation: Callable[..., None]
) -> None:
    xyz = geodetic_to_itrf(lat, lon, h)
    lat2, lon2, h2 = itrf_to_geodetic(xyz)
    back = geodetic_to_itrf(lat2, lon2, h2)
    error = float(np.abs(back - xyz).max())
    record_validation(
        "Geodesy", "WGS84 geodetic round trip (Vermeille 2011)", "property test",
        "random points, heights -500 km to 50,000 km", 0.1, error * 1e3, "mm",
    )  # fmt: skip
    assert error < 1e-4
    assert abs(float(h2) - h) < 1e-4


def test_vectorized_shapes() -> None:
    lat = np.linspace(-1.5, 1.5, 12).reshape(3, 4)
    xyz = geodetic_to_itrf(lat, 0.3, 1000.0)
    assert xyz.shape == (3, 4, 3)
    la, lo, h = itrf_to_geodetic(xyz)
    assert la.shape == lo.shape == h.shape == (3, 4)
    np.testing.assert_allclose(la, lat, atol=1e-12)


def test_validation_errors() -> None:
    with pytest.raises(FrameError):
        geodetic_to_itrf(2.0, 0.0, 0.0)
    with pytest.raises(FrameError):
        Geodetic(2.0, 0.0, 0.0)
    with pytest.raises(FrameError):
        Geodetic(0.0, float("nan"), 0.0)
    with pytest.raises(FrameError):
        itrf_to_geodetic([1.0, 2.0])
    with pytest.raises(FrameError):
        itrf_to_geodetic([10.0, 10.0, 10.0])  # next to the geocentre
