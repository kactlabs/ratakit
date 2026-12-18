"""Validation of the analytic Sun and Moon positions against ERFA (SOFA)."""

from collections.abc import Callable

import numpy as np
import pytest

from ratakit import EpochArray, Frame, moon_position, sun_position

erfa = pytest.importorskip("erfa")

AU = 149597870700.0
ARCSEC = np.pi / 648000.0
JD = 2451545.0 + np.linspace(-9000.0, 9000.0, 300)  # 1975 .. 2025


def _epochs() -> EpochArray:
    # TT days since J2000 -> TAI days/seconds
    tt = JD - 2451545.0
    days = np.floor(tt).astype(np.int64)
    secs = (tt - days) * 86400.0 - 32.184
    return EpochArray(days, secs)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = np.sum(a * b, 1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def test_sun_matches_erfa_earth_ephemeris(record_validation: Callable[..., None]) -> None:
    pvh, _ = erfa.epv00(JD, 0.0)
    ref = -pvh["p"].reshape(-1, 3) * AU  # geocentric Sun = - heliocentric Earth
    ours = sun_position(_epochs(), Frame.GCRF)
    direction = float(np.degrees(_angle(ours, ref)).max() * 3600)
    record_validation(
        "Sun and Moon", "Sun direction (Meeus chapter 25)", "ERFA epv00", "300 epochs, 1975-2025",
        40.0, direction, "arcsec",
    )  # fmt: skip
    assert direction < 40.0  # Meeus chapter 25: 34 arcsec max
    assert np.abs(np.linalg.norm(ours, axis=1) / np.linalg.norm(ref, axis=1) - 1).max() < 1e-4
    assert np.linalg.norm(ours - ref, axis=1).max() / AU < 3e-4


def test_moon_matches_erfa_moon98(record_validation: Callable[..., None]) -> None:
    ref = np.array([erfa.moon98(j, 0.0)["p"] for j in JD]).reshape(-1, 3) * AU
    ours = moon_position(_epochs(), Frame.GCRF)
    direction = float(np.degrees(_angle(ours, ref)).max() * 3600)
    position_km = float(np.linalg.norm(ours - ref, axis=1).max()) / 1e3
    record_validation(
        "Sun and Moon", "Moon direction (truncated Brown series)", "ERFA moon98",
        "300 epochs, 1975-2025", 330.0, direction, "arcsec",
    )  # fmt: skip
    record_validation(
        "Sun and Moon", "Moon position", "ERFA moon98", "300 epochs, 1975-2025", 600.0,
        position_km, "km",
    )  # fmt: skip
    assert direction < 330.0
    assert position_km < 600.0
