"""The interface shared by all propagators."""

from __future__ import annotations

from typing import Protocol

from ratakit.frames import Frame
from ratakit.orbits import State, StateArray
from ratakit.time import Epoch, EpochArray

__all__ = ["Propagator"]


class Propagator(Protocol):
    """Anything that can predict states at given epochs.

    ``propagate`` returns a :class:`State` for an :class:`Epoch` and a :class:`StateArray` for an
    :class:`EpochArray`. ``frame=None`` selects the propagator's natural frame (the orbit's own
    frame for :class:`KeplerPropagator`, TEME for SGP4).
    """

    def propagate(
        self, epoch: Epoch | EpochArray, frame: Frame | None = None
    ) -> State | StateArray:
        """Return the state(s) at ``epoch``, expressed in ``frame``."""
        ...
