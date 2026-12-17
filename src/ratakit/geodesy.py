"""Geodetic coordinates on the WGS84 ellipsoid.

Latitude is in ``[-pi/2, pi/2]`` and longitude in ``(-pi, pi]`` (east positive), the
conventional ranges for geodetic coordinates. Heights are above the ellipsoid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit._impl.constants import WGS84_A_M, WGS84_F
from ratakit.errors import FrameError

__all__ = ["Geodetic", "geodetic_to_itrf", "itrf_to_geodetic"]

_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_itrf(lat_rad: ArrayLike, lon_rad: ArrayLike, h_m: ArrayLike) -> NDArray[np.float64]:
    """Convert geodetic coordinates to ITRF Cartesian positions [m].

    Args:
        lat_rad: Geodetic latitude [rad].
        lon_rad: Longitude [rad].
        h_m: Height above the WGS84 ellipsoid [m].

    Returns:
        Array ``(..., 3)``.

    Raises:
        FrameError: If a latitude lies outside ``[-pi/2, pi/2]``.
    """
    lat, lon, h = np.broadcast_arrays(
        np.asarray(lat_rad, dtype=np.float64),
        np.asarray(lon_rad, dtype=np.float64),
        np.asarray(h_m, dtype=np.float64),
    )
    if np.any(np.abs(lat) > math.pi / 2 + 1e-15):
        raise FrameError("geodetic latitude must be within [-pi/2, pi/2]")
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    n = WGS84_A_M / np.sqrt(1.0 - _E2 * sin_lat**2)  # prime-vertical radius of curvature
    out: NDArray[np.float64] = np.stack(
        [
            (n + h) * cos_lat * np.cos(lon),
            (n + h) * cos_lat * np.sin(lon),
            (n * (1.0 - _E2) + h) * sin_lat,
        ],
        axis=-1,
    )
    return out


def itrf_to_geodetic(
    xyz_m: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Convert ITRF Cartesian positions [m] to geodetic ``(lat_rad, lon_rad, h_m)``.

    Closed-form solution of Vermeille (2011), "Direct transformation from geocentric
    coordinates to geodetic coordinates", J. Geodesy 76, eqs. 8-14, which is accurate to
    machine precision at all altitudes.

    Args:
        xyz_m: Positions, shape ``(..., 3)``.

    Raises:
        FrameError: For positions too close to the geocentre for the formula to apply
            (inside the evolute of the ellipsoid).
    """
    xyz = np.asarray(xyz_m, dtype=np.float64)
    if xyz.shape[-1] != 3:
        raise FrameError("positions must have shape (..., 3)")
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    e2 = _E2
    e4 = e2 * e2
    p = (x * x + y * y) / WGS84_A_M**2
    q = (1.0 - e2) / WGS84_A_M**2 * z * z
    r = (p + q - e4) / 6.0
    if np.any(r <= 0.0):
        raise FrameError("position is too close to the Earth's centre for geodetic conversion")
    s = e4 * p * q / (4.0 * r**3)
    t = np.cbrt(1.0 + s + np.sqrt(s * (2.0 + s)))
    u = r * (1.0 + t + 1.0 / t)
    v = np.sqrt(u * u + e4 * q)
    w = e2 * (u + v - q) / (2.0 * v)
    k = np.sqrt(u + v + w * w) - w
    rho = np.hypot(x, y)
    d = k * rho / (k + e2)
    lat = 2.0 * np.arctan2(z, d + np.hypot(d, z))
    h = (k + e2 - 1.0) / k * np.hypot(d, z)
    lon = np.arctan2(y, x)
    return lat, lon, h


@dataclass(frozen=True)
class Geodetic:
    """A point in WGS84 geodetic coordinates.

    Attributes:
        lat_rad: Geodetic latitude [rad].
        lon_rad: Longitude, east positive [rad].
        h_m: Height above the ellipsoid [m].
    """

    lat_rad: float
    lon_rad: float
    h_m: float

    def __post_init__(self) -> None:
        """Validate the latitude range."""
        if not (math.isfinite(self.lat_rad) and abs(self.lat_rad) <= math.pi / 2):
            raise FrameError("geodetic latitude must be within [-pi/2, pi/2]")
        if not (math.isfinite(self.lon_rad) and math.isfinite(self.h_m)):
            raise FrameError("longitude and height must be finite")

    @classmethod
    def from_deg(cls, lat_deg: float, lon_deg: float, h_m: float = 0.0) -> Geodetic:
        """Create from degrees (latitude, east longitude) and a height in metres."""
        return cls(math.radians(lat_deg), math.radians(lon_deg), h_m)

    @classmethod
    def from_itrf(cls, xyz_m: ArrayLike) -> Geodetic:
        """Create from a single ITRF position [m]."""
        lat, lon, h = itrf_to_geodetic(np.asarray(xyz_m, dtype=np.float64).reshape(3))
        return cls(float(lat), float(lon), float(h))

    @property
    def lat_deg(self) -> float:
        """Latitude in degrees."""
        return math.degrees(self.lat_rad)

    @property
    def lon_deg(self) -> float:
        """Longitude in degrees."""
        return math.degrees(self.lon_rad)

    def to_itrf(self) -> NDArray[np.float64]:
        """Return the ITRF position [m] as an array of shape ``(3,)``."""
        return geodetic_to_itrf(self.lat_rad, self.lon_rad, self.h_m)
