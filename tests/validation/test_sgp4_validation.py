"""Validation of TLE parsing and SGP4 against Vallado's verification set (AIAA 2006-6753).

Reference vectors are the Fortran implementation's TEME output (tests/data/sgp4/tforverf.out)
for the 32 element sets in SGP4-VER.TLE, fetched by tests/data/generators/fetch_sgp4_vectors.py.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from ratakit import EpochArray, Sgp4Error, Sgp4Propagator, Tle, propagate_tles

DATA = Path(__file__).resolve().parents[1] / "data" / "sgp4"
#: Vallado's file deliberately contains wrong checksums for these test objects.
BAD_CHECKSUM = {33333, 33334, 33335}
#: SGP4 reports error 3 (perturbed eccentricity out of range) for this object; the Fortran
#: output prints the state from before the error, so it is not a valid comparison vector.
SGP4_ERROR_OBJECTS = {33334: 3}
POSITION_TOL_M = 1e-3  # requirement 5.3: 1 mm
VELOCITY_TOL_MPS = 1e-6  # requirement 5.3: 1 um/s


def _load_tles() -> dict[int, Tle]:
    lines = [ln.rstrip() for ln in (DATA / "SGP4-VER.TLE").read_text().splitlines()]
    out: dict[int, Tle] = {}
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 "):
            l1, l2 = lines[i][:69], lines[i + 1][:69]  # columns beyond 69 hold test controls
            satnum = int(l1[2:7])
            out[satnum] = Tle.from_lines(l1, l2, verify_checksum=satnum not in BAD_CHECKSUM)
            i += 2
        else:
            i += 1
    return out


def _load_reference() -> dict[int, np.ndarray]:
    ref: dict[int, list[list[float]]] = {}
    current = None
    for line in (DATA / "tforverf.out").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == "xx":
            current = int(parts[0])
            ref[current] = []
        elif current is not None and len(parts) >= 7:
            ref[current].append([float(x) for x in parts[:7]])
    return {k: np.array(v) for k, v in ref.items()}


TLES = _load_tles()
REFERENCE = _load_reference()


def test_all_verification_objects_are_present() -> None:
    assert len(TLES) == 32
    assert set(TLES) == set(REFERENCE)
    assert sum(len(v) for v in REFERENCE.values()) == 641


VALID = sorted(set(TLES) - set(SGP4_ERROR_OBJECTS))


@pytest.mark.parametrize("satnum", VALID)
def test_sgp4_matches_vallado_vectors_within_1mm_and_1um_per_s(
    satnum: int, record_validation: Callable[..., None]
) -> None:
    tle = TLES[satnum]
    rows = REFERENCE[satnum]
    epochs = EpochArray.from_epochs([tle.epoch + float(t) * 60.0 for t in rows[:, 0]])
    states = Sgp4Propagator(tle).propagate(epochs)
    expected_m = rows[:, 1:4] * 1e3
    expected_mps = rows[:, 4:7] * 1e3
    position = float(np.abs(states.pv[:, :3] - expected_m).max())
    velocity = float(np.abs(states.pv[:, 3:] - expected_mps).max())
    scenario = "31 objects of SGP4-VER.TLE, 640 vectors (TEME)"
    record_validation(
        "SGP4/SDP4", "Position", "Vallado et al. 2006 verification vectors", scenario, 1.0,
        position * 1e3, "mm",
    )  # fmt: skip
    record_validation(
        "SGP4/SDP4", "Velocity", "Vallado et al. 2006 verification vectors", scenario, 1.0,
        velocity * 1e6, "um/s",
    )  # fmt: skip
    assert position < POSITION_TOL_M
    assert velocity < VELOCITY_TOL_MPS


def test_batch_api_matches_vallado_vectors() -> None:
    satnums = VALID
    # Every satellite has its own reference times, so propagate one TLE per call.
    tles = [TLES[s] for s in satnums]
    for satnum, tle in zip(satnums, tles, strict=True):
        rows = REFERENCE[satnum][:5]
        epochs = EpochArray.from_epochs([tle.epoch + float(t) * 60.0 for t in rows[:, 0]])
        states, errors = propagate_tles([tle], epochs)
        assert states.shape == (1, len(rows), 6) and not errors.any()
        assert np.abs(states[0, :, :3] - rows[:, 1:4] * 1e3).max() < POSITION_TOL_M
        assert np.abs(states[0, :, 3:] - rows[:, 4:7] * 1e3).max() < VELOCITY_TOL_MPS


def test_tle_epoch_matches_reference_calendar_time() -> None:
    # tforverf.out lists the UTC calendar time of each row, e.g. 2000 6 28 0:50:19.733568.
    tle = TLES[5]
    assert (tle.epoch + 360.0 * 60.0).to_iso(digits=6) == "2000-06-28T00:50:19.733568Z"
    assert (tle.epoch + 4320.0 * 60.0).to_iso(digits=6) == "2000-06-30T18:50:19.733568Z"


def test_operation_modes_differ_only_where_the_reports_do() -> None:
    differing = 0
    for satnum in VALID:
        tle = TLES[satnum]
        rows = REFERENCE[satnum]
        epochs = EpochArray.from_epochs([tle.epoch + float(t) * 60.0 for t in rows[:, 0]])
        a = Sgp4Propagator(tle, operation_mode="afspc").propagate(epochs).pv
        i = Sgp4Propagator(tle, operation_mode="improved").propagate(epochs).pv
        differing += int(np.abs(a - i).max() > 1.0)
    assert 0 < differing < len(VALID)  # improved mode matters for some orbits, not all


def test_epoch_is_utc_day_fraction() -> None:
    tle = TLES[5]
    assert tle.epoch.to_iso(digits=6) == "2000-06-27T18:50:19.733568Z"


@pytest.mark.parametrize(("satnum", "code"), sorted(SGP4_ERROR_OBJECTS.items()))
def test_sgp4_errors_are_typed_not_panics(satnum: int, code: int) -> None:
    tle = TLES[satnum]
    with pytest.raises(Sgp4Error) as info:
        Sgp4Propagator(tle).propagate(tle.epoch)
    assert info.value.code == code
    states, errors = propagate_tles([tle], tle.epoch)
    assert errors[0, 0] == code and np.isnan(states[0, 0]).all()
