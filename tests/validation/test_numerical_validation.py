"""Validation of the numerical propagator against Orekit 13.x (orekit-jpype 13.1.9.1).

Scenario: tests/data/orekit/leo_scenario.json (LEO, a = 6900 km, i = 97.5 deg, 100 kg,
2 m^2, Cd 2.2, Cr 1.5), 7 days, EGM96 20x20, Harris-Priester drag, cannonball SRP with conical
shadow, Sun and Moon point masses. Orekit integrated each case with DormandPrince853 at a 1e-8 m
tolerance (tests/data/generators/orekit_leo_reference.py).

Orekit takes the Sun and Moon from JPL DE-440; Ratakit uses analytic series by default (about
34 arcseconds for the Sun). To validate the force models themselves, the requirement tests run
Ratakit with Orekit's Sun and Moon positions (tests/data/orekit/leo_ephemerides.csv). A separate
test records the additional error of the default analytic ephemerides.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import ratakit.propagation.forces as forces_module
from ratakit import (
    Drag,
    Epoch,
    EpochArray,
    Frame,
    HarmonicGravity,
    NumericalPropagator,
    SolarRadiationPressure,
    State,
    ThirdBody,
)
from ratakit.propagation.forces import ForceModel

DATA = Path(__file__).resolve().parents[1] / "data" / "orekit"
SCENARIO = json.loads((DATA / "leo_scenario.json").read_text())
EPOCH = Epoch.from_iso(SCENARIO["epoch_utc"])
SPACECRAFT = SCENARIO["spacecraft"]


def _reference(case: str) -> np.ndarray:
    return np.loadtxt(DATA / f"leo_{case}.csv", delimiter=",", skiprows=3)


def _forces(case: str) -> list[ForceModel]:
    sc = SPACECRAFT
    forces: list[ForceModel] = [HarmonicGravity(20, 20)]
    if case in ("gravity_third_body", "full"):
        forces += [ThirdBody("sun"), ThirdBody("moon")]
    if case in ("gravity_drag", "full"):
        forces.append(Drag(sc["area_m2"], sc["cd"], sc["mass_kg"]))
    if case in ("gravity_srp", "full"):
        forces.append(SolarRadiationPressure(sc["area_m2"], sc["cr"], sc["mass_kg"]))
    return forces


def _position_errors(case: str) -> np.ndarray:
    rows = _reference(case)
    epochs = EpochArray.from_epochs([EPOCH + float(t) for t in rows[:, 0]])
    state = State(EPOCH, Frame.GCRF, SCENARIO["pv_m_mps"])
    result = NumericalPropagator(state, _forces(case)).run(epochs)
    assert result.states is not None and not result.stopped_early
    errors: np.ndarray = np.linalg.norm(result.states.pv[:, :3] - rows[:, 1:4], axis=1)
    return errors


@pytest.fixture
def orekit_ephemerides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the force environment use Orekit's DE-440 Sun and Moon positions."""
    table = np.loadtxt(DATA / "leo_ephemerides.csv", delimiter=",", skiprows=3)
    sun = CubicSpline(table[:, 0], table[:, 1:4])
    moon = CubicSpline(table[:, 0], table[:, 4:7])

    def patched(spline: CubicSpline) -> Callable[[EpochArray, Frame], np.ndarray]:
        def position(epochs: EpochArray, frame: Frame) -> np.ndarray:
            assert frame is Frame.GCRF
            out: np.ndarray = spline(epochs.seconds_since(EPOCH))
            return out

        return position

    monkeypatch.setattr(forces_module, "sun_position", patched(sun))
    monkeypatch.setattr(forces_module, "moon_position", patched(moon))


SCENARIO_7D = "7-day LEO (6900 km, 97.5 deg), 336 positions"


def test_gravity_field_alone_matches_orekit_within_5_cm(
    record_validation: Callable[..., None],
) -> None:
    # No ephemerides involved: EGM96 20x20 with the IAU 2006/2000A Earth orientation.
    error = float(_position_errors("gravity").max())
    record_validation(
        "Numerical propagation", "EGM96 20x20 gravity", "Orekit 13 (DormandPrince853, 1e-8 m)",
        SCENARIO_7D, 0.05, error, "m",
    )  # fmt: skip
    assert error < 0.05


@pytest.mark.slow
@pytest.mark.usefixtures("orekit_ephemerides")
def test_full_force_model_matches_orekit_within_5_m_over_7_days(
    record_validation: Callable[..., None],
) -> None:
    # Requirement 7.4 with identical ephemerides (measured: 0.78 m).
    error = float(_position_errors("full").max())
    record_validation(
        "Numerical propagation", "Full model (gravity, drag, SRP, Sun, Moon), same ephemerides",
        "Orekit 13 with its DE-440 Sun and Moon", SCENARIO_7D, 5.0, error, "m",
    )  # fmt: skip
    assert error < 5.0


@pytest.mark.slow
def test_full_force_model_with_analytic_ephemerides_is_within_15_m(
    record_validation: Callable[..., None],
) -> None:
    # Default configuration. The analytic Sun direction error (about 34 arcseconds) moves the
    # Harris-Priester diurnal bulge, which accounts for nearly all of the difference
    # (measured: 9.4 m after 7 days).
    error = float(_position_errors("full").max())
    record_validation(
        "Numerical propagation", "Full model, Ratakit analytic Sun and Moon (default)",
        "Orekit 13 with DE-440", SCENARIO_7D, 15.0, error, "m",
    )  # fmt: skip
    assert error < 15.0


@pytest.mark.parametrize(
    ("case", "tolerance_m"), [("gravity_third_body", 0.05), ("gravity_drag", 0.05)]
)
@pytest.mark.usefixtures("orekit_ephemerides")
def test_individual_forces_match_orekit(
    case: str, tolerance_m: float, record_validation: Callable[..., None]
) -> None:
    # Measured: 0.2 mm (third body) and 1.9 mm (drag) beyond the gravity-only difference.
    error = float(_position_errors(case).max())
    label = {
        "gravity_third_body": "Gravity + Sun and Moon",
        "gravity_drag": "Gravity + Harris-Priester drag",
    }
    record_validation(
        "Numerical propagation", label[case] + ", same ephemerides", "Orekit 13", SCENARIO_7D,
        tolerance_m, error, "m",
    )  # fmt: skip
    assert error < tolerance_m
