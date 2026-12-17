"""SGP4/SDP4 propagation of TLEs.

Output is in the TEME frame by default (the frame SGP4 is defined in) and can be converted to
any :class:`~ratakit.frames.Frame`. Positions are in metres and velocities in m/s.

Elapsed time since the TLE epoch is the exact SI time difference, so a leap second between
the epoch and the target is counted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray

from ratakit._impl import sgp4_backend as backend
from ratakit.data import DataContext
from ratakit.errors import Sgp4Error
from ratakit.frames import Frame, rotation
from ratakit.io.tle import Tle
from ratakit.orbits import State, StateArray
from ratakit.time import Epoch, EpochArray

__all__ = ["Sgp4Propagator", "propagate_tles"]

_KM = 1e3


def _as_epoch_array(epochs: Epoch | EpochArray) -> EpochArray:
    return EpochArray.from_epochs([epochs]) if isinstance(epochs, Epoch) else epochs


def _to_frame(
    pv: NDArray[np.float64],
    epochs: EpochArray,
    frame: Frame,
    ctx: DataContext | None,
) -> NDArray[np.float64]:
    """Rotate TEME states ``(..., M, 6)`` to ``frame``; the M axis matches ``epochs``."""
    if frame is Frame.TEME:
        return pv
    rot, rate = rotation(Frame.TEME, frame, epochs, ctx)
    r_in, v_in = pv[..., :3], pv[..., 3:]
    r_out = np.einsum("mij,...mj->...mi", rot, r_in)
    v_out = np.einsum("mij,...mj->...mi", rot, v_in) + np.einsum("mij,...mj->...mi", rate, r_in)
    out: NDArray[np.float64] = np.concatenate([r_out, v_out], axis=-1)
    return out


def _propagate_one(
    sat: Any, tle: Tle, epochs: EpochArray
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Propagate one satellite to all epochs; returns TEME states (M, 6) in m, m/s and codes."""
    tsince_min = epochs.seconds_since(tle.epoch) / 60.0
    err, r, v = backend.propagate_tsince(sat, tsince_min)
    return np.concatenate([r, v], axis=-1) * _KM, err


class Sgp4Propagator:
    """SGP4/SDP4 propagator for one TLE.

    Args:
        tle: The element set.
        gravity: Gravity constants: ``"wgs72"`` (default, as the TLE was fitted), ``"wgs84"`` or
            ``"wgs72old"``.
        operation_mode: ``"afspc"`` (default) reproduces the Vallado/Spacetrack Report #3
            verification vectors; ``"improved"`` uses the later corrections and can differ by
            hundreds of metres for some orbits.

    Raises:
        Sgp4Error: If the gravity model or mode is unknown, or SGP4 rejects the elements.
    """

    def __init__(self, tle: Tle, gravity: str = "wgs72", operation_mode: str = "afspc") -> None:
        """Initialise the SGP4 record from the TLE."""
        self._tle = tle
        line1, line2 = tle.to_lines()
        self._sat = backend.make_satrec(line1, line2, gravity, operation_mode)
        self._gm = float(self._sat.mu) * 1e9  # km^3/s^2 -> m^3/s^2

    @property
    def tle(self) -> Tle:
        """The element set this propagator was built from."""
        return self._tle

    @overload
    def propagate(
        self, epoch: Epoch, frame: Frame | None = ..., ctx: DataContext | None = ...
    ) -> State: ...
    @overload
    def propagate(
        self, epoch: EpochArray, frame: Frame | None = ..., ctx: DataContext | None = ...
    ) -> StateArray: ...
    @overload
    def propagate(
        self, epoch: Epoch | EpochArray, frame: Frame | None = ..., ctx: DataContext | None = ...
    ) -> State | StateArray: ...
    def propagate(
        self,
        epoch: Epoch | EpochArray,
        frame: Frame | None = None,
        ctx: DataContext | None = None,
    ) -> State | StateArray:
        """Propagate to one epoch or an array of epochs.

        Args:
            epoch: Target epoch(s).
            frame: Output frame (default: TEME, the frame SGP4 is defined in).
            ctx: Data context for frames that need EOP (default: the active context).

        Returns:
            A :class:`State` for an Epoch, or a :class:`StateArray` for an EpochArray.

        Raises:
            Sgp4Error: If SGP4 reports an error (for example decay) at any epoch. The error
                carries the SGP4 code. Use :func:`propagate_tles` to keep failed rows as NaN.
        """
        epochs = _as_epoch_array(epoch)
        out_frame = frame if frame is not None else Frame.TEME
        pv, err = _propagate_one(self._sat, self._tle, epochs)
        if np.any(err != 0):
            first = int(np.argmax(err != 0))
            code = int(err[first])
            raise Sgp4Error(
                f"SGP4 error {code} at {epochs[first].to_iso(digits=3)} "
                f"({int(np.count_nonzero(err))} of {len(epochs)} epochs failed): "
                f"{backend.error_message(code)}",
                code=code,
            )
        pv = _to_frame(pv, epochs, out_frame, ctx)
        if isinstance(epoch, Epoch):
            return State(epoch, out_frame, pv[0], self._gm)
        return StateArray(epoch, out_frame, pv, self._gm)


def propagate_tles(
    tles: Sequence[Tle],
    epochs: Epoch | EpochArray,
    frame: Frame = Frame.TEME,
    *,
    gravity: str = "wgs72",
    operation_mode: str = "afspc",
    ctx: DataContext | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Propagate K TLEs to M epochs in one call.

    Args:
        tles: The K element sets.
        epochs: One Epoch or an EpochArray of M epochs.
        frame: Output frame (default TEME).
        gravity: See :class:`Sgp4Propagator`.
        operation_mode: See :class:`Sgp4Propagator`.
        ctx: Data context for frames that need EOP.

    Returns:
        ``(states, errors)``: ``states`` has shape ``(K, M, 6)`` in m and m/s, and ``errors``
        has shape ``(K, M)`` with the SGP4 error code (0 means success). Rows with a non-zero
        code are NaN.

    Raises:
        Sgp4Error: If a TLE cannot be initialised (the message names the satellite number).
    """
    ea = _as_epoch_array(epochs)
    states = np.empty((len(tles), len(ea), 6))
    errors = np.empty((len(tles), len(ea)), dtype=np.int64)
    for k, tle in enumerate(tles):
        line1, line2 = tle.to_lines()
        try:
            sat = backend.make_satrec(line1, line2, gravity, operation_mode)
        except Sgp4Error as exc:
            raise Sgp4Error(f"TLE {k} (satellite {tle.satellite_number}): {exc}", exc.code) from exc
        states[k], errors[k] = _propagate_one(sat, tle, ea)
    return _to_frame(states, ea, frame, ctx), errors
