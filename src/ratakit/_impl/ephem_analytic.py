"""Low-precision analytic Sun and Moon ephemerides.

Reference: O. Montenbruck and E. Gill, "Satellite Orbits", Springer 2000, section 3.3.2
(Moon: the truncated Brown series of section 3.3.2 "Lunar coordinates") and J. Meeus,
"Astronomical Algorithms" chapter 25 (Sun). Both return geocentric positions in the mean equator and
equinox of J2000 (EME2000). ``t`` is TT Julian centuries since J2000.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit._impl.rotations import ARCSEC_TO_RAD, TWO_PI
from ratakit._impl.teme import mean_obliquity_1980, precession_matrix_1976

FloatArray = NDArray[np.float64]

#: Mean obliquity of the ecliptic at J2000 [rad] (23.43929111 degrees).
OBLIQUITY_J2000_RAD = np.radians(23.43929111)

_AU_M = 149597870700.0


def _frac(x: FloatArray) -> FloatArray:
    out: FloatArray = x - np.floor(x)
    return out


def _ecliptic_to_equatorial(lon: FloatArray, lat: FloatArray, radius: FloatArray) -> FloatArray:
    """Convert ecliptic (J2000) spherical coordinates to equatorial Cartesian [m]."""
    x = radius * np.cos(lon) * np.cos(lat)
    y = radius * np.sin(lon) * np.cos(lat)
    z = radius * np.sin(lat)
    ce, se = np.cos(OBLIQUITY_J2000_RAD), np.sin(OBLIQUITY_J2000_RAD)
    out: FloatArray = np.stack([x, ce * y - se * z, se * y + ce * z], axis=-1)
    return out


def sun_position_eme2000(t: ArrayLike) -> FloatArray:
    """Geocentric Sun position [m], shape ``(N, 3)``, EME2000.

    Geometric position from the series of J. Meeus, "Astronomical Algorithms" (2nd ed., 1998)
    chapter 25: mean longitude ``L0 = 280.46646 + 36000.76983 T + 0.0003032 T^2`` degrees, mean
    anomaly ``M = 357.52911 + 35999.05029 T - 0.0001537 T^2`` degrees, equation of the centre
    with three terms, and the distance from the orbit's eccentricity. The longitude refers to the
    mean equinox of date; it is converted to EME2000 with the IAU 1976 precession. Measured
    against ERFA ``epv00`` over 1975-2025 the direction error is at most 34 arcseconds (12
    arcseconds rms) and the distance error 7e-5 relative.
    """
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    l0 = np.radians(280.46646 + 36000.76983 * tt + 0.0003032 * tt**2)
    m = np.radians(357.52911 + 35999.05029 * tt - 0.0001537 * tt**2)
    ecc = 0.016708634 - 0.000042037 * tt - 0.0000001267 * tt**2
    centre = np.radians(
        (1.914602 - 0.004817 * tt - 0.000014 * tt**2) * np.sin(m)
        + (0.019993 - 0.000101 * tt) * np.sin(2.0 * m)
        + 0.000289 * np.sin(3.0 * m)
    )
    lon = l0 + centre
    radius = 1.000001018 * (1.0 - ecc**2) / (1.0 + ecc * np.cos(m + centre)) * _AU_M
    eps = mean_obliquity_1980(tt)
    of_date = np.stack(
        [
            radius * np.cos(lon),
            radius * np.sin(lon) * np.cos(eps),
            radius * np.sin(lon) * np.sin(eps),
        ],
        axis=-1,
    )
    # Mean equator and equinox of date -> EME2000: transpose of the precession matrix.
    out: FloatArray = np.einsum("nji,nj->ni", precession_matrix_1976(tt), of_date)
    return out


def moon_position_eme2000(t: ArrayLike) -> FloatArray:
    """Geocentric Moon position [m], shape ``(N, 3)``, EME2000.

    Truncated Brown theory (Montenbruck and Gill section 3.3.2): 14 longitude terms, 7
    latitude terms and 9 distance terms. Measured against ERFA ``moon98`` over 1975-2025:
    up to 4.5 arcminutes in direction and 470 km in position.
    """
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    arc = ARCSEC_TO_RAD
    l0 = _frac(0.606433 + 1336.851344 * tt)  # mean longitude [rev]
    el = TWO_PI * _frac(0.374897 + 1325.552410 * tt)  # Moon mean anomaly
    elp = TWO_PI * _frac(0.993133 + 99.997361 * tt)  # Sun mean anomaly
    d = TWO_PI * _frac(0.827361 + 1236.853086 * tt)  # mean elongation
    f = TWO_PI * _frac(0.259086 + 1342.227825 * tt)  # argument of latitude

    dl = (
        22640.0 * np.sin(el)
        - 4586.0 * np.sin(el - 2 * d)
        + 2370.0 * np.sin(2 * d)
        + 769.0 * np.sin(2 * el)
        - 668.0 * np.sin(elp)
        - 412.0 * np.sin(2 * f)
        - 212.0 * np.sin(2 * el - 2 * d)
        - 206.0 * np.sin(el + elp - 2 * d)
        + 192.0 * np.sin(el + 2 * d)
        - 165.0 * np.sin(elp - 2 * d)
        - 125.0 * np.sin(d)
        - 110.0 * np.sin(el + elp)
        + 148.0 * np.sin(el - elp)
        - 55.0 * np.sin(2 * f - 2 * d)
    )
    lon = TWO_PI * _frac(l0 + dl / 1296.0e3)
    s = f + (dl + 412.0 * np.sin(2 * f) + 541.0 * np.sin(elp)) * arc
    h = f - 2 * d
    n = (
        -526.0 * np.sin(h)
        + 44.0 * np.sin(el + h)
        - 31.0 * np.sin(-el + h)
        - 23.0 * np.sin(elp + h)
        + 11.0 * np.sin(-elp + h)
        - 25.0 * np.sin(-2 * el + f)
        + 21.0 * np.sin(-el + f)
    )
    lat = (18520.0 * np.sin(s) + n) * arc
    radius = (
        385000.0
        - 20905.0 * np.cos(el)
        - 3699.0 * np.cos(2 * d - el)
        - 2956.0 * np.cos(2 * d)
        - 570.0 * np.cos(2 * el)
        + 246.0 * np.cos(2 * el - 2 * d)
        - 205.0 * np.cos(elp - 2 * d)
        - 171.0 * np.cos(el + 2 * d)
        - 152.0 * np.cos(el + elp - 2 * d)
    ) * 1e3
    return _ecliptic_to_equatorial(lon, lat, radius)
