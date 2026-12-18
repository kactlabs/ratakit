"""Performance benchmarks (pytest-benchmark).

Run with::

    pytest benchmarks                       # timings table
    pytest benchmarks --benchmark-json=out.json

Benchmarks marked with a target assert the performance targets of design.md (and requirements
10.4 and 10.5) on the mean time; the others only record timings. With ``--benchmark-disable``
each function runs once and no target is checked.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ratakit import (
    AnomalyType,
    Drag,
    EclipseDetector,
    ElevationMask,
    Epoch,
    EpochArray,
    Frame,
    GroundStation,
    HarmonicGravity,
    Keplerian,
    KeplerPropagator,
    NumericalPropagator,
    Oem,
    Sgp4Propagator,
    SolarRadiationPressure,
    ThirdBody,
    find_events,
    find_passes,
    get_data_context,
    parse_tle_file,
    propagate_tles,
    read_oem,
    transform_states,
    write_oem,
)

TLE = parse_tle_file(
    (
        Path(__file__).resolve().parents[1] / "tests" / "data" / "orekit" / "iss_events.tle"
    ).read_text()
)[0]
EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
LEO = Keplerian(6.9e6, 0.001, 1.7, 0.7, 1.6, 0.0, AnomalyType.MEAN, EPOCH, Frame.GCRF).to_state()
STATION = GroundStation("Toronto", 43.65, -79.38, 76.0, ElevationMask.constant(10.0))


@pytest.fixture(scope="module", autouse=True)
def _warm_data() -> None:
    """Load the EOP data and series tables once, outside the timed runs."""
    get_data_context()
    transform_states(LEO.pv, EPOCH, Frame.GCRF, Frame.ITRF)
    transform_states(LEO.pv, EPOCH, Frame.GCRF, Frame.TEME)


def _check(benchmark: Any, target_s: float) -> None:
    stats = getattr(benchmark, "stats", None)
    if stats is not None:  # None with --benchmark-disable
        mean = stats.stats.mean
        assert mean < target_s, f"mean {mean:.3f} s exceeds the {target_s} s target"


def _run(benchmark: Any, function: Callable[[], object], rounds: int = 3) -> object:
    return benchmark.pedantic(function, rounds=rounds, iterations=1, warmup_rounds=1)


# ---- SGP4 ------------------------------------------------------------------------------------
def test_sgp4_batch_1000_tles_1440_epochs(benchmark: Any) -> None:
    """Requirement 10.4 and design target: under 3 s."""
    epochs = Epoch.range(TLE.epoch, duration_s=86340.0, step_s=60.0)
    tles = [TLE] * 1000
    states, errors = _run(benchmark, lambda: propagate_tles(tles, epochs))  # type: ignore[misc]
    assert states.shape == (1000, 1440, 6) and not errors.any()
    _check(benchmark, 3.0)


def test_sgp4_one_satellite_one_day_to_gcrf(benchmark: Any) -> None:
    epochs = Epoch.range(TLE.epoch, duration_s=86400.0, step_s=60.0)
    sat = Sgp4Propagator(TLE)
    _run(benchmark, lambda: sat.propagate(epochs, Frame.GCRF), rounds=5)


# ---- frames ----------------------------------------------------------------------------------
EPOCHS_1E5 = Epoch.range(EPOCH, duration_s=86400.0, step_s=86400.0 / 99999)
STATES_1E5 = np.tile(LEO.pv, (len(EPOCHS_1E5), 1))


def test_gcrf_to_itrf_1e5_states(benchmark: Any) -> None:
    """Design target: 1e5 GCRF to ITRF transforms (IAU 2006/2000A) under 1 s."""
    out = _run(benchmark, lambda: transform_states(STATES_1E5, EPOCHS_1E5, Frame.GCRF, Frame.ITRF))
    assert np.shape(out) == (100000, 6)
    _check(benchmark, 1.0)


def test_gcrf_to_teme_1e5_states(benchmark: Any) -> None:
    _run(benchmark, lambda: transform_states(STATES_1E5, EPOCHS_1E5, Frame.GCRF, Frame.TEME))


def test_epoch_array_julian_dates_utc_1e5(benchmark: Any) -> None:
    from ratakit import TimeScale

    _run(benchmark, lambda: EPOCHS_1E5.jd(TimeScale.UTC), rounds=5)


# ---- propagators -----------------------------------------------------------------------------
def test_kepler_1e5_epochs(benchmark: Any) -> None:
    prop = KeplerPropagator(LEO)
    _run(benchmark, lambda: prop.propagate(EPOCHS_1E5), rounds=5)


def test_numerical_one_day_leo_20x20_gravity(benchmark: Any) -> None:
    """Requirement 10.5 and design target: under 5 s."""
    epochs = Epoch.range(EPOCH, duration_s=86400.0, step_s=60.0)
    prop = NumericalPropagator(LEO, [HarmonicGravity(20, 20)])
    out = _run(benchmark, lambda: prop.propagate(epochs))
    assert len(out) == 1441  # type: ignore[arg-type]
    _check(benchmark, 5.0)


def test_numerical_one_day_leo_full_force_model(benchmark: Any) -> None:
    forces = [
        HarmonicGravity(20, 20),
        Drag(area_m2=2.0, cd=2.2, mass_kg=100.0),
        SolarRadiationPressure(area_m2=2.0, cr=1.5, mass_kg=100.0),
        ThirdBody("sun"),
        ThirdBody("moon"),
    ]
    epochs = Epoch.range(EPOCH, duration_s=86400.0, step_s=60.0)
    prop = NumericalPropagator(LEO, forces)
    _run(benchmark, lambda: prop.propagate(epochs), rounds=2)


# ---- events and I/O --------------------------------------------------------------------------
def test_find_passes_7_days_iss(benchmark: Any) -> None:
    sat = Sgp4Propagator(TLE)
    passes = _run(benchmark, lambda: find_passes(sat, STATION, TLE.epoch, TLE.epoch + 7 * 86400.0))
    assert len(passes) == 42  # type: ignore[arg-type]


def test_find_eclipses_7_days_iss(benchmark: Any) -> None:
    sat = Sgp4Propagator(TLE)
    _run(
        benchmark,
        lambda: find_events(sat, EclipseDetector("umbra"), TLE.epoch, TLE.epoch + 7 * 86400.0),
    )


def test_oem_write_and_read_10000_lines(benchmark: Any) -> None:
    epochs = Epoch.range(EPOCH, duration_s=9999 * 10.0, step_s=10.0)
    states = KeplerPropagator(LEO).propagate(epochs)
    oem = Oem.from_states(states, "SAT", "2024-001A", "BENCH", creation_date=EPOCH)
    back = _run(benchmark, lambda: read_oem(write_oem(oem)))
    assert len(back.segments[0].epochs) == 10000  # type: ignore[attr-defined]


def test_epoch_array_from_epochs_1e4(benchmark: Any) -> None:
    items = [EPOCH + 60.0 * k for k in range(10000)]
    _run(benchmark, lambda: EpochArray.from_epochs(items), rounds=5)
