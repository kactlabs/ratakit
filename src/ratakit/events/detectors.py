"""Event detectors: scalar functions g of the state whose zeros are the events.

A detector's ``g`` takes a :class:`~ratakit.orbits.StateArray` (in any frame) and returns one
value per state; it is evaluated for many epochs at once. Events are the zero crossings of g.
``direction`` selects which crossings are reported: ``+1`` increasing only, ``-1`` decreasing
only, ``0`` both.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from ratakit._impl.shadow import shadow_angles_array
from ratakit.bodies import EARTH, SUN, sun_position
from ratakit.data import DataContext
from ratakit.errors import EventError
from ratakit.events.station import GroundStation
from ratakit.frames import Frame, transform_states
from ratakit.orbits import StateArray

__all__ = [
    "ApsideDetector",
    "EclipseDetector",
    "ElevationDetector",
    "EventDetector",
    "FunctionDetector",
    "NodeDetector",
]

FloatArray = NDArray[np.float64]


class EventDetector(Protocol):
    """Interface of an event detector."""

    name: str
    direction: int

    def g(self, states: StateArray) -> FloatArray:
        """Return the event function at each state (events are its zero crossings)."""
        ...

    def label(self, increasing: bool) -> str:
        """Describe an event with the given crossing direction (for example ``"AOS"``)."""
        ...


def _check_direction(direction: int) -> int:
    if direction not in (-1, 0, 1):
        raise EventError("direction must be -1 (decreasing), 0 (both) or +1 (increasing)")
    return direction


def _in_frame(states: StateArray, frame: Frame, ctx: DataContext | None) -> FloatArray:
    if states.frame is frame:
        return states.pv
    return transform_states(states.pv, states.epochs, states.frame, frame, ctx)


class ElevationDetector:
    """Visibility from a ground station: ``g = elevation - mask(azimuth)``.

    Increasing crossings are acquisitions of signal (AOS), decreasing ones losses (LOS).
    """

    def __init__(
        self, station: GroundStation, direction: int = 0, ctx: DataContext | None = None
    ) -> None:
        """Watch ``station``'s elevation mask."""
        self.station = station
        self.direction = _check_direction(direction)
        self.name = f"elevation {station.name}"
        self._ctx = ctx

    def g(self, states: StateArray) -> FloatArray:
        """Return elevation minus the mask [rad]."""
        angles = self.station.look_angles(states, self._ctx)
        out: FloatArray = angles.elevation_rad - self.station.mask.minimum_elevation_rad(
            angles.azimuth_rad
        )
        return out

    def label(self, increasing: bool) -> str:
        """Return ``"AOS"`` or ``"LOS"``."""
        return "AOS" if increasing else "LOS"


class EclipseDetector:
    """Entry into and exit from the Earth's umbra or penumbra.

    Uses the conical shadow of the WGS84 ellipsoid and the analytic Sun position, the same
    geometry as :class:`~ratakit.propagation.forces.SolarRadiationPressure`. For ``"umbra"``,
    ``g = c - (b - a)``; for ``"penumbra"`` (any part of the Sun hidden), ``g = c - (a + b)``,
    where ``a`` and ``b`` are the apparent radii of the Sun and the Earth and ``c`` their angular
    separation. ``g`` is positive outside the region, so decreasing crossings are entries.
    """

    def __init__(
        self,
        kind: Literal["umbra", "penumbra"] = "umbra",
        direction: int = 0,
        ctx: DataContext | None = None,
    ) -> None:
        """Select the shadow region."""
        if kind not in ("umbra", "penumbra"):
            raise EventError(f"eclipse kind must be 'umbra' or 'penumbra', got {kind!r}")
        self.kind = kind
        self.direction = _check_direction(direction)
        self.name = f"{kind} eclipse"
        self._ctx = ctx

    def g(self, states: StateArray) -> FloatArray:
        """Return the angular margin to the shadow boundary [rad]."""
        pv = _in_frame(states, Frame.ITRF, self._ctx)
        sun = sun_position(states.epochs, Frame.ITRF)
        a, b, c = shadow_angles_array(
            pv[:, :3], sun, EARTH.eq_radius_m, SUN.eq_radius_m, EARTH.flattening
        )
        out: FloatArray = c - (b - a) if self.kind == "umbra" else c - (a + b)
        return out

    def label(self, increasing: bool) -> str:
        """Return for example ``"umbra entry"`` or ``"umbra exit"``."""
        return f"{self.kind} {'exit' if increasing else 'entry'}"


class NodeDetector:
    """Crossings of the equatorial plane of an inertial frame: ``g = z``.

    Increasing crossings are ascending nodes, decreasing ones descending nodes.
    """

    def __init__(
        self, frame: Frame = Frame.GCRF, direction: int = 0, ctx: DataContext | None = None
    ) -> None:
        """Watch the equator of ``frame`` (default GCRF)."""
        self.frame = frame
        self.direction = _check_direction(direction)
        self.name = f"node ({frame.value})"
        self._ctx = ctx

    def g(self, states: StateArray) -> FloatArray:
        """Return the z coordinate in the detector's frame [m]."""
        out: FloatArray = _in_frame(states, self.frame, self._ctx)[:, 2]
        return out

    def label(self, increasing: bool) -> str:
        """Return ``"ascending node"`` or ``"descending node"``."""
        return "ascending node" if increasing else "descending node"


class ApsideDetector:
    """Perigee and apogee passages: ``g = r . v`` (zero radial velocity) in GCRF.

    ``r . v`` increases through zero at perigee and decreases through zero at apogee.
    """

    def __init__(self, direction: int = 0, ctx: DataContext | None = None) -> None:
        """Watch both apsides unless ``direction`` selects one."""
        self.direction = _check_direction(direction)
        self.name = "apside"
        self._ctx = ctx

    def g(self, states: StateArray) -> FloatArray:
        """Return ``r . v`` [m^2/s]."""
        pv = _in_frame(states, Frame.GCRF, self._ctx)
        out: FloatArray = np.sum(pv[:, :3] * pv[:, 3:], axis=1)
        return out

    def label(self, increasing: bool) -> str:
        """Return ``"perigee"`` or ``"apogee"``."""
        return "perigee" if increasing else "apogee"


class FunctionDetector:
    """A user-defined event function.

    Args:
        function: Maps a :class:`~ratakit.orbits.StateArray` to an array of g values. It must be
            continuous in time; events are its zero crossings.
        name: Name used in event labels.
        direction: Crossings to report (see the module docstring).
    """

    def __init__(
        self,
        function: Callable[[StateArray], FloatArray],
        name: str = "function",
        direction: int = 0,
    ) -> None:
        """Wrap ``function``."""
        self._function = function
        self.name = name
        self.direction = _check_direction(direction)

    def g(self, states: StateArray) -> FloatArray:
        """Return ``function(states)`` as a float array.

        Raises:
            EventError: If the function does not return one finite value per state.
        """
        values = np.asarray(self._function(states), dtype=np.float64)
        if values.shape != (len(states),):
            raise EventError(f"{self.name}: event function must return one value per state")
        return values

    def label(self, increasing: bool) -> str:
        """Return for example ``"function increasing"``."""
        return f"{self.name} {'increasing' if increasing else 'decreasing'}"
