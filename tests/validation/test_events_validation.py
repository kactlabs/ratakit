"""Validation of event detection against Orekit 13.x (orekit-jpype 13.1.9.1).

The ISS TLE in tests/data/orekit/iss_events.tle is propagated for 7 days by Orekit's
TLEPropagator and by Ratakit's SGP4 (tests/data/generators/orekit_events_reference.py). The
station is at 43.65 N, 79.38 W, 76 m with a 10 degree mask. Orekit's eclipses use the DE-440
Sun, Ratakit's the analytic series, which explains the larger eclipse-time difference.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from ratakit import (
    ApsideDetector,
    EclipseDetector,
    ElevationDetector,
    ElevationMask,
    GroundStation,
    NodeDetector,
    Sgp4Propagator,
    find_events,
    find_passes,
    parse_tle_file,
)
from ratakit.events import EventDetector

DATA = Path(__file__).resolve().parents[1] / "data" / "orekit"
TLE = parse_tle_file((DATA / "iss_events.tle").read_text())[0]
SAT = Sgp4Propagator(TLE)
STATION = GroundStation("Toronto", 43.65, -79.38, 76.0, ElevationMask.constant(10.0))
START, END = TLE.epoch, TLE.epoch + 7 * 86400.0


def _reference() -> dict[str, list[tuple[bool, float, float]]]:
    out: dict[str, list[tuple[bool, float, float]]] = {}
    for line in (DATA / "iss_events.csv").read_text().splitlines():
        if line.startswith(("#", "kind")):
            continue
        kind, increasing, t, value = line.split(",")
        out.setdefault(kind, []).append((increasing == "1", float(t), float(value)))
    return out


REFERENCE = _reference()


@pytest.mark.parametrize(
    ("kind", "detector", "tolerance_s"),
    [
        ("elevation", ElevationDetector(STATION), 0.01),  # measured 0.5 ms
        ("node", NodeDetector(), 0.01),  # measured 0.9 ms
        ("apside", ApsideDetector(), 0.01),  # measured 0.9 ms
        ("umbra", EclipseDetector("umbra"), 0.1),  # measured 27 ms (analytic Sun)
        ("penumbra", EclipseDetector("penumbra"), 0.1),  # measured 27 ms (analytic Sun)
    ],
)
def test_event_times_match_orekit(
    kind: str, detector: EventDetector, tolerance_s: float, record_validation: Callable[..., None]
) -> None:
    ours = find_events(SAT, detector, START, END)
    expected = REFERENCE[kind]
    assert len(ours) == len(expected)
    assert [e.increasing for e in ours] == [r[0] for r in expected]
    t_ours = np.array([(e.epoch - START).total_seconds() for e in ours])
    t_ref = np.array([r[1] for r in expected])
    error = float(np.abs(t_ours - t_ref).max())
    names = {
        "elevation": "AOS/LOS times (10 deg mask)", "node": "Node times", "apside": "Apside times",
        "umbra": "Umbra entry/exit times (analytic Sun)",
        "penumbra": "Penumbra entry/exit times (analytic Sun)",
    }  # fmt: skip
    record_validation(
        "Events", names[kind], "Orekit 13 detectors, same TLE",
        f"ISS, 7 days, {len(ours)} events", tolerance_s * 1e3, error * 1e3, "ms",
    )  # fmt: skip
    assert error < tolerance_s


def test_passes_match_orekit_within_1_s_and_0_01_deg(
    record_validation: Callable[..., None],
) -> None:
    # Requirement 8.5. Orekit's AOS/LOS come from its ElevationDetector, the maxima from its
    # ElevationExtremumDetector.
    passes = find_passes(SAT, STATION, START, END)
    crossings = REFERENCE["elevation"]
    maxima = REFERENCE["elevation_extremum"]
    assert len(passes) == len(maxima) == len(crossings) // 2 == 42
    aos = np.array([(p.aos - START).total_seconds() for p in passes])
    los = np.array([(p.los - START).total_seconds() for p in passes])
    tca = np.array([(p.tca - START).total_seconds() for p in passes])
    assert np.abs(aos - np.array([c[1] for c in crossings[0::2]])).max() < 1.0
    assert np.abs(los - np.array([c[1] for c in crossings[1::2]])).max() < 1.0
    assert np.abs(tca - np.array([m[1] for m in maxima])).max() < 1.0  # measured 4 ms
    max_el = np.array([p.max_elevation_deg for p in passes])
    scenario = "ISS over Toronto, 10 deg mask, 7 days, 42 passes"
    record_validation(
        "Events", "Pass AOS and LOS", "Orekit 13 ElevationDetector", scenario, 1000.0,
        1e3 * max(
            np.abs(aos - np.array([c[1] for c in crossings[0::2]])).max(),
            np.abs(los - np.array([c[1] for c in crossings[1::2]])).max(),
        ),
        "ms",
    )  # fmt: skip
    record_validation(
        "Events", "Time of maximum elevation", "Orekit 13 ElevationExtremumDetector", scenario,
        1000.0, 1e3 * float(np.abs(tca - np.array([m[1] for m in maxima])).max()), "ms",
    )  # fmt: skip
    record_validation(
        "Events", "Maximum elevation", "Orekit 13 ElevationExtremumDetector", scenario, 0.01,
        float(np.abs(max_el - np.array([m[2] for m in maxima])).max()), "deg",
    )  # fmt: skip
    assert np.abs(max_el - np.array([m[2] for m in maxima])).max() < 0.01  # measured 6e-5 deg


def test_short_pass_inside_one_sampling_interval_is_found() -> None:
    # Pass 37 rises 0.15 deg above the mask for 47 s, less than the 60 s sampling step.
    passes = find_passes(SAT, STATION, START, END)
    short = [p for p in passes if p.duration_s < 60.0]
    assert len(short) == 1
    assert short[0].max_elevation_deg == pytest.approx(10.1545, abs=1e-3)
