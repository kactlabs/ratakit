"""Central-body constants and analytic Sun and Moon positions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ratakit._impl import ephem_analytic
from ratakit._impl.constants import EARTH_GM_EGM96_M3S2, WGS84_A_M, WGS84_F
from ratakit.errors import OrbitError
from ratakit.frames import Frame, rotation
from ratakit.time import Epoch, EpochArray

__all__ = [
    "ASTRONOMICAL_UNIT_M",
    "EARTH",
    "MOON",
    "SUN",
    "Body",
    "moon_position",
    "sun_position",
]

#: IAU 2012 astronomical unit [m].
ASTRONOMICAL_UNIT_M = 149597870700.0


@dataclass(frozen=True)
class Body:
    """A celestial body.

    Attributes:
        name: Body name.
        gm_m3s2: Gravitational parameter GM [m^3/s^2].
        eq_radius_m: Equatorial radius [m].
        flattening: Geometric flattening ``(a - b) / a`` (0 for a sphere).
    """

    name: str
    gm_m3s2: float
    eq_radius_m: float
    flattening: float

    def __post_init__(self) -> None:
        """Validate the constants."""
        if not (self.gm_m3s2 > 0 and self.eq_radius_m > 0 and 0 <= self.flattening < 1):
            raise OrbitError(f"invalid constants for body {self.name!r}")

    @property
    def polar_radius_m(self) -> float:
        """Polar radius [m]."""
        return self.eq_radius_m * (1.0 - self.flattening)


#: Earth: WGS84 ellipsoid with the EGM96 gravitational parameter.
EARTH = Body("Earth", EARTH_GM_EGM96_M3S2, WGS84_A_M, WGS84_F)
#: Sun: IAU 2015 nominal GM and solar radius.
SUN = Body("Sun", 1.3271244e20, 6.957e8, 0.0)
#: Moon: GM from the DE430/LP150Q era (4.9028e12) and the mean radius (spherical).
MOON = Body("Moon", 4.9028e12, 1.7374e6, 0.0)


def _positions(
    epochs: Epoch | EpochArray, frame: Frame, eme2000: NDArray[np.float64]
) -> NDArray[np.float64]:
    rot, _ = rotation(Frame.EME2000, frame, epochs)
    out: NDArray[np.float64] = np.einsum("nij,nj->ni", rot, eme2000)
    return out[0] if isinstance(epochs, Epoch) else out


def _centuries(epochs: Epoch | EpochArray) -> NDArray[np.float64]:
    if isinstance(epochs, Epoch):
        days, secs = np.array([epochs.days]), np.array([epochs.seconds])
    else:
        days, secs = np.asarray(epochs.days), np.asarray(epochs.seconds)
    out: NDArray[np.float64] = (days + (secs + 32.184) / 86400.0) / 36525.0
    return out


def sun_position(epochs: Epoch | EpochArray, frame: Frame = Frame.GCRF) -> NDArray[np.float64]:
    """Geocentric position of the Sun [m] from an analytic series (Meeus, chapter 25).

    Accuracy is about 34 arcseconds in direction and 7e-5 of the distance over 1975-2025. That
    suits third-body and radiation-pressure models; JPL ephemerides are planned for v0.2.

    Args:
        epochs: One Epoch (returns ``(3,)``) or an EpochArray (returns ``(N, 3)``).
        frame: Output frame (default GCRF).
    """
    return _positions(epochs, frame, ephem_analytic.sun_position_eme2000(_centuries(epochs)))


def moon_position(epochs: Epoch | EpochArray, frame: Frame = Frame.GCRF) -> NDArray[np.float64]:
    """Geocentric position of the Moon [m] from a truncated Brown series.

    Accuracy is a few arcminutes in direction and about 500 km in position.

    Args:
        epochs: One Epoch (returns ``(3,)``) or an EpochArray (returns ``(N, 3)``).
        frame: Output frame (default GCRF).
    """
    return _positions(epochs, frame, ephem_analytic.moon_position_eme2000(_centuries(epochs)))
