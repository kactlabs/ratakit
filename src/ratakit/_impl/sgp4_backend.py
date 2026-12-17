"""Thin wrapper over the ``sgp4`` package (Vallado's reference SGP4/SDP4, MIT licence).

Only this module imports ``sgp4``, so the backend can be replaced later. Times are minutes
since the TLE epoch, so leap seconds between the epoch and the target are handled by the
caller through exact SI elapsed time.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sgp4.api import SGP4_ERRORS, WGS72, WGS72OLD, WGS84, Satrec  # type: ignore[import-untyped]

from ratakit.errors import Sgp4Error

FloatArray = NDArray[np.float64]

GRAVITY_MODELS = {"wgs72": WGS72, "wgs84": WGS84, "wgs72old": WGS72OLD}
#: AFSPC mode reproduces the Spacetrack Report #3 / Vallado verification vectors; improved
#: mode applies later corrections (for example the Lyddane choice) and differs for some orbits.
OPERATION_MODES = {"afspc": "a", "improved": "i"}
#: Days between the SGP4 epoch origin (1949-12-31 00:00 UT) and JD 0 (JD 2433281.5).
_SGP4_EPOCH_JD = 2433281.5


def make_satrec(line1: str, line2: str, gravity: str, operation_mode: str) -> Satrec:
    """Initialise an SGP4 satellite record from validated TLE lines.

    The SGP4 error flag set during initialisation is not treated as fatal: it is re-evaluated
    at each propagation, where it is reported per epoch (Vallado's verification set contains
    objects that flag it at initialisation yet propagate correctly).

    Raises:
        Sgp4Error: For an unknown gravity model or operation mode.
    """
    if gravity not in GRAVITY_MODELS:
        raise Sgp4Error(f"unknown gravity model {gravity!r}; use one of {sorted(GRAVITY_MODELS)}")
    if operation_mode not in OPERATION_MODES:
        raise Sgp4Error(
            f"unknown operation mode {operation_mode!r}; use one of {sorted(OPERATION_MODES)}"
        )
    grav = GRAVITY_MODELS[gravity]
    sat = Satrec.twoline2rv(line1, line2, grav)
    if OPERATION_MODES[operation_mode] == "a":
        afspc = Satrec()
        afspc.sgp4init(
            grav,
            "a",
            sat.satnum,
            sat.jdsatepoch + sat.jdsatepochF - _SGP4_EPOCH_JD,
            sat.bstar,
            sat.ndot,
            sat.nddot,
            sat.ecco,
            sat.argpo,
            sat.inclo,
            sat.mo,
            sat.no_kozai,
            sat.nodeo,
        )
        afspc.jdsatepoch, afspc.jdsatepochF = sat.jdsatepoch, sat.jdsatepochF
        sat = afspc
    return sat


def propagate_tsince(
    sat: Satrec, tsince_min: FloatArray
) -> tuple[NDArray[np.int64], FloatArray, FloatArray]:
    """Propagate to ``tsince_min`` minutes after the TLE epoch.

    Returns:
        ``(errors, r_km, v_kms)`` with shapes ``(M,)``, ``(M, 3)`` and ``(M, 3)``. Rows with a
        non-zero SGP4 error code hold NaN.
    """
    t = np.asarray(tsince_min, dtype=np.float64)
    jd = np.full(t.shape, sat.jdsatepoch)
    fr = sat.jdsatepochF + t / 1440.0
    err, r, v = sat.sgp4_array(jd, fr)
    return err.astype(np.int64), np.asarray(r), np.asarray(v)


def error_message(code: int) -> str:
    """Return the SGP4 description of an error code."""
    return str(SGP4_ERRORS.get(code, f"unknown SGP4 error {code}"))
