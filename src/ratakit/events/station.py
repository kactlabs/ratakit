"""Ground stations, elevation masks and look angles.

Look angles are topocentric: azimuth from north toward east in ``[0, 2*pi)``, elevation above
the plane normal to the WGS84 ellipsoid (geodetic zenith), range and range rate. The station is
fixed in ITRF, so the range rate is the projection of the satellite's ITRF velocity on the line
of sight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit.data import DataContext
from ratakit.errors import EventError
from ratakit.frames import Frame, transform_states
from ratakit.geodesy import Geodetic
from ratakit.orbits import State, StateArray
from ratakit.time import EpochArray

__all__ = ["ElevationMask", "GroundStation", "LookAngles"]

FloatArray = NDArray[np.float64]
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, eq=False)
class ElevationMask:
    """Minimum elevation as a function of azimuth.

    Use :meth:`constant` or :meth:`table`. A table is interpolated linearly in azimuth and
    wraps around at 360 degrees.

    Attributes:
        azimuth_rad: Azimuth nodes [rad], strictly increasing in ``[0, 2*pi)``.
        elevation_rad: Minimum elevation at each node [rad].
    """

    azimuth_rad: FloatArray
    elevation_rad: FloatArray

    @classmethod
    def constant(cls, elevation_deg: float) -> ElevationMask:
        """Return a mask with the same minimum elevation in every direction."""
        if not -90.0 <= elevation_deg <= 90.0:
            raise EventError("mask elevation must be within [-90, 90] degrees")
        return cls(np.array([0.0]), np.array([math.radians(elevation_deg)]))

    @classmethod
    def table(cls, azimuth_deg: ArrayLike, elevation_deg: ArrayLike) -> ElevationMask:
        """Return a mask interpolated between ``(azimuth, elevation)`` points.

        Raises:
            EventError: For mismatched or empty arrays, azimuths outside ``[0, 360)`` or not
                strictly increasing, or elevations outside ``[-90, 90]``.
        """
        az = np.asarray(azimuth_deg, dtype=np.float64)
        el = np.asarray(elevation_deg, dtype=np.float64)
        if az.ndim != 1 or az.shape != el.shape or az.size == 0:
            raise EventError("mask azimuths and elevations must be 1-D arrays of equal length")
        if np.any((az < 0.0) | (az >= 360.0)) or np.any(np.diff(az) <= 0.0):
            raise EventError("mask azimuths must be strictly increasing within [0, 360)")
        if np.any(np.abs(el) > 90.0) or not np.all(np.isfinite(el)):
            raise EventError("mask elevations must be within [-90, 90] degrees")
        return cls(np.radians(az), np.radians(el))

    def minimum_elevation_rad(self, azimuth_rad: ArrayLike) -> FloatArray:
        """Return the minimum elevation [rad] at the given azimuths [rad]."""
        az = np.mod(np.asarray(azimuth_rad, dtype=np.float64), _TWO_PI)
        if self.azimuth_rad.size == 1:
            return np.full(az.shape, float(self.elevation_rad[0]))
        out: FloatArray = np.interp(az, self.azimuth_rad, self.elevation_rad, period=_TWO_PI)
        return out


class LookAngles(NamedTuple):
    """Topocentric look angles from a ground station, one value per state.

    Attributes:
        azimuth_rad: Azimuth from north toward east, ``[0, 2*pi)``.
        elevation_rad: Elevation above the local horizontal plane, ``[-pi/2, pi/2]``.
        range_m: Distance from the station [m].
        range_rate_mps: Rate of change of the range [m/s] (positive when receding).
    """

    azimuth_rad: FloatArray
    elevation_rad: FloatArray
    range_m: FloatArray
    range_rate_mps: FloatArray


@dataclass(frozen=True, eq=False)
class GroundStation:
    """A ground station on the WGS84 ellipsoid.

    Args:
        name: Station name.
        lat_deg: Geodetic latitude [deg].
        lon_deg: Longitude, east positive [deg].
        alt_m: Height above the ellipsoid [m].
        mask: Elevation mask (default: 0 degrees everywhere).
    """

    name: str
    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0
    mask: ElevationMask = field(default_factory=lambda: ElevationMask.constant(0.0))
    _geodetic: Geodetic = field(init=False, repr=False)
    _position: FloatArray = field(init=False, repr=False)
    _enu: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the location and precompute the topocentric basis."""
        geodetic = Geodetic.from_deg(self.lat_deg, self.lon_deg, self.alt_m)
        lat, lon = geodetic.lat_rad, geodetic.lon_rad
        east = np.array([-math.sin(lon), math.cos(lon), 0.0])
        north = np.array(
            [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
        )
        up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
        object.__setattr__(self, "_geodetic", geodetic)
        object.__setattr__(self, "_position", geodetic.to_itrf())
        object.__setattr__(self, "_enu", np.stack([east, north, up]))

    @property
    def geodetic(self) -> Geodetic:
        """The station location."""
        return self._geodetic

    @property
    def position_itrf_m(self) -> FloatArray:
        """Station position in ITRF [m]."""
        return self._position.copy()

    def look_angles(self, states: State | StateArray, ctx: DataContext | None = None) -> LookAngles:
        """Return azimuth, elevation, range and range rate for each state.

        Args:
            states: Satellite state(s) in any frame; they are converted to ITRF.
            ctx: Data context for the frame conversion (default: the active context).

        Returns:
            :class:`LookAngles` with arrays of shape ``(N,)`` (``(1,)`` for a single State).
        """
        if isinstance(states, State):
            epochs = EpochArray.from_epochs([states.epoch])
            pv = states.pv[None, :]
        else:
            epochs, pv = states.epochs, states.pv
        if states.frame is not Frame.ITRF:
            pv = transform_states(pv, epochs, states.frame, Frame.ITRF, ctx)
        rel = pv[:, :3] - self._position
        enu = rel @ self._enu.T
        rng = np.linalg.norm(rel, axis=1)
        azimuth = np.mod(np.arctan2(enu[:, 0], enu[:, 1]), _TWO_PI)
        elevation = np.arcsin(np.clip(enu[:, 2] / rng, -1.0, 1.0))
        range_rate = np.sum(rel * pv[:, 3:], axis=1) / rng
        return LookAngles(azimuth, elevation, rng, range_rate)
