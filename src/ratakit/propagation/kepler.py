"""Two-body (Keplerian) propagation with universal variables."""

from __future__ import annotations

import math
from typing import overload

import numpy as np

from ratakit._impl import kepler_solver as ks
from ratakit.data import DataContext
from ratakit.errors import PropagationError
from ratakit.frames import Frame, transform_states
from ratakit.orbits import Circular, Equinoctial, Keplerian, State, StateArray
from ratakit.time import Epoch, EpochArray

__all__ = ["KeplerPropagator"]

_PSEUDO_INERTIAL = frozenset({Frame.GCRF, Frame.EME2000, Frame.TEME, Frame.TOD, Frame.MOD})


class KeplerPropagator:
    """Propagate an orbit under point-mass gravity.

    The solution uses universal variables, so elliptic, parabolic and hyperbolic orbits (and
    straight-line radial motion) are all handled by one algorithm. For elliptic orbits time is
    reduced modulo the period, so propagating by whole periods returns the initial state and
    accuracy does not degrade with the number of revolutions.

    Args:
        orbit: A :class:`State`, or :class:`Keplerian`, :class:`Equinoctial` or
            :class:`Circular` elements. It must be expressed in an inertial (or
            pseudo-inertial) frame.

    Raises:
        PropagationError: If the orbit's frame is Earth-fixed (ITRF).
    """

    def __init__(self, orbit: State | Keplerian | Equinoctial | Circular) -> None:
        """Store the initial state."""
        state = orbit if isinstance(orbit, State) else orbit.to_state()
        if state.frame not in _PSEUDO_INERTIAL:
            raise PropagationError(
                f"two-body propagation needs an inertial frame, not {state.frame.value}"
            )
        self._state = state

    @property
    def initial_state(self) -> State:
        """The state the propagation starts from."""
        return self._state

    @property
    def period_s(self) -> float:
        """Orbital period [s], or ``inf`` for parabolic and hyperbolic orbits."""
        pv = self._state.pv
        return float(ks.period_from_state(pv[:3], pv[3:], self._state.gm_m3s2))

    @property
    def is_bound(self) -> bool:
        """True for elliptic orbits."""
        return math.isfinite(self.period_s)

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
        """Return the state(s) at one epoch or an array of epochs.

        Args:
            epoch: Target epoch(s); earlier than the initial epoch propagates backward.
            frame: Output frame (default: the frame of the initial orbit).
            ctx: Data context for frames that need EOP.

        Raises:
            PropagationError: If the solver fails, for example for a collision course or an
                interval so long on a hyperbola that the distance overflows.
        """
        state = self._state
        if isinstance(epoch, Epoch):
            dt = np.array([(epoch - state.epoch).total_seconds()])
        else:
            dt = epoch.seconds_since(state.epoch)
        r, v = ks.propagate_universal(state.pv[:3], state.pv[3:], dt, state.gm_m3s2)
        pv = np.concatenate([r, v], axis=-1)
        out_frame = frame if frame is not None else state.frame
        if out_frame is not state.frame:
            times = epoch if isinstance(epoch, EpochArray) else EpochArray.from_epochs([epoch])
            pv = transform_states(pv, times, state.frame, out_frame, ctx)
        if isinstance(epoch, Epoch):
            return State(epoch, out_frame, pv[0], state.gm_m3s2)
        return StateArray(epoch, out_frame, pv, state.gm_m3s2)
