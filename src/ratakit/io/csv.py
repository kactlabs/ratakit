"""CSV export of state arrays.

The file starts with comment lines that give the frame, time scale and units, then a header row
and one row per state::

    # frame: GCRF
    # time_scale: UTC
    # units: m, m/s
    epoch,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps
    2024-03-01T12:00:00.000000000,6878137.0,0.0,0.0,0.0,7612.6,0.0

Values are written with the shortest decimal form that reads back to the same float, so a
reader recovers the exact numbers.
"""

from __future__ import annotations

import os
from pathlib import Path

from ratakit.orbits import StateArray
from ratakit.time import TimeScale

__all__ = ["write_csv"]

_COLUMNS = "epoch,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps"


def write_csv(
    states: StateArray,
    path: str | os.PathLike[str] | None = None,
    *,
    time_scale: TimeScale = TimeScale.UTC,
    epoch_digits: int = 9,
) -> str:
    """Return the states as CSV text and optionally write it to ``path``.

    Args:
        states: The states to export (in their own frame).
        path: File to write (UTF-8, Unix line endings); ``None`` only returns the text.
        time_scale: Time scale of the epoch column (written without a ``Z`` suffix).
        epoch_digits: Fractional-second digits of the epochs.

    Returns:
        The CSV text.
    """
    lines = [
        f"# frame: {states.frame.value}",
        f"# time_scale: {time_scale.value}",
        "# units: m, m/s",
        _COLUMNS,
    ]
    for epoch, row in zip(states.epochs, states.pv, strict=True):
        stamp = epoch.to_iso(time_scale, digits=epoch_digits).removesuffix("Z")
        lines.append(stamp + "," + ",".join(repr(float(v)) for v in row))
    text = "\n".join(lines) + "\n"
    if path is not None:
        Path(path).write_text(text, encoding="utf-8", newline="\n")
    return text
