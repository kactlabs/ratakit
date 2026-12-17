"""Atmospheric density models for drag: Harris-Priester and a piecewise exponential model.

Heights are geodetic altitudes above the WGS84 ellipsoid in metres; densities are kg/m^3.
"""

from __future__ import annotations

import math

import numpy as np

# Harris-Priester minimum and maximum density versus altitude for mean solar activity.
# Montenbruck and Gill, "Satellite Orbits", Springer 2000, table 3.8 (g/km^3), converted to
# kg/m^3; values as tabulated in Orekit's HarrisPriester (Apache-2.0). Columns: altitude [m],
# minimum density, maximum density.
_HP_TABLE = np.array(
    [
        [100e3, 4.974e-07, 4.974e-07],
        [120e3, 2.490e-08, 2.490e-08],
        [130e3, 8.377e-09, 8.710e-09],
        [140e3, 3.899e-09, 4.059e-09],
        [150e3, 2.122e-09, 2.215e-09],
        [160e3, 1.263e-09, 1.344e-09],
        [170e3, 8.008e-10, 8.758e-10],
        [180e3, 5.283e-10, 6.010e-10],
        [190e3, 3.617e-10, 4.297e-10],
        [200e3, 2.557e-10, 3.162e-10],
        [210e3, 1.839e-10, 2.396e-10],
        [220e3, 1.341e-10, 1.853e-10],
        [230e3, 9.949e-11, 1.455e-10],
        [240e3, 7.488e-11, 1.157e-10],
        [250e3, 5.709e-11, 9.308e-11],
        [260e3, 4.403e-11, 7.555e-11],
        [270e3, 3.430e-11, 6.182e-11],
        [280e3, 2.697e-11, 5.095e-11],
        [290e3, 2.139e-11, 4.226e-11],
        [300e3, 1.708e-11, 3.526e-11],
        [320e3, 1.099e-11, 2.511e-11],
        [340e3, 7.214e-12, 1.819e-11],
        [360e3, 4.824e-12, 1.337e-11],
        [380e3, 3.274e-12, 9.955e-12],
        [400e3, 2.249e-12, 7.492e-12],
        [420e3, 1.558e-12, 5.684e-12],
        [440e3, 1.091e-12, 4.355e-12],
        [460e3, 7.701e-13, 3.362e-12],
        [480e3, 5.474e-13, 2.612e-12],
        [500e3, 3.916e-13, 2.042e-12],
        [520e3, 2.819e-13, 1.605e-12],
        [540e3, 2.042e-13, 1.267e-12],
        [560e3, 1.488e-13, 1.005e-12],
        [580e3, 1.092e-13, 7.997e-13],
        [600e3, 8.070e-14, 6.390e-13],
        [620e3, 6.012e-14, 5.123e-13],
        [640e3, 4.519e-14, 4.121e-13],
        [660e3, 3.430e-14, 3.325e-13],
        [680e3, 2.632e-14, 2.691e-13],
        [700e3, 2.043e-14, 2.185e-13],
        [720e3, 1.607e-14, 1.779e-13],
        [740e3, 1.281e-14, 1.452e-13],
        [760e3, 1.036e-14, 1.190e-13],
        [780e3, 8.496e-15, 9.776e-14],
        [800e3, 7.069e-15, 8.059e-14],
        [840e3, 4.680e-15, 5.741e-14],
        [880e3, 3.200e-15, 4.210e-14],
        [920e3, 2.210e-15, 3.130e-14],
        [960e3, 1.560e-15, 2.360e-14],
        [1000e3, 1.150e-15, 1.810e-14],
    ]
)
HP_MIN_ALTITUDE_M = float(_HP_TABLE[0, 0])
HP_MAX_ALTITUDE_M = float(_HP_TABLE[-1, 0])
#: Lag of the diurnal bulge behind the Sun in right ascension [rad].
HP_LAG_RAD = math.radians(30.0)
_HP_ALT = _HP_TABLE[:, 0]


def harris_priester_density(altitude_m: float, cos_psi: float, n: float = 4.0) -> float:
    """Return the Harris-Priester density at an altitude and angle to the diurnal bulge.

    Density interpolates exponentially between table altitudes. Between the minimum and
    maximum profiles it varies as ``cos^n(psi / 2)``, where ``psi`` is the angle between the
    satellite and the apex of the diurnal bulge (n = 2 for low, 6 for polar inclinations).

    Args:
        altitude_m: Geodetic altitude [m]. Below 100 km the value at 100 km is returned (no
            extrapolation into denser air); above 1000 km the density is zero.
        cos_psi: Cosine of the angle between the satellite and the bulge apex.
        n: Exponent of the cosine law, 2 to 6.
    """
    if altitude_m > HP_MAX_ALTITUDE_M:
        return 0.0
    h = max(altitude_m, HP_MIN_ALTITUDE_M)
    i = min(int(np.searchsorted(_HP_ALT, h, side="right")) - 1, len(_HP_ALT) - 2)
    frac = (h - _HP_ALT[i]) / (_HP_ALT[i + 1] - _HP_ALT[i])
    rho_min = _HP_TABLE[i, 1] * (_HP_TABLE[i + 1, 1] / _HP_TABLE[i, 1]) ** frac
    rho_max = _HP_TABLE[i, 2] * (_HP_TABLE[i + 1, 2] / _HP_TABLE[i, 2]) ** frac
    half = max(0.5 * (1.0 + cos_psi), 0.0)  # cos^2(psi/2)
    cos_pow = half ** (0.5 * n) if half > 1e-24 else 0.0
    return float(rho_min + (rho_max - rho_min) * cos_pow)


# Exponential atmosphere: base altitude [km], base density [kg/m^3], scale height [km].
# Vallado, "Fundamentals of Astrodynamics and Applications", 4th ed., table 8-4.
_EXP_TABLE = np.array(
    [
        [0, 1.225, 7.249],
        [25, 3.899e-2, 6.349],
        [30, 1.774e-2, 6.682],
        [40, 3.972e-3, 7.554],
        [50, 1.057e-3, 8.382],
        [60, 3.206e-4, 7.714],
        [70, 8.770e-5, 6.549],
        [80, 1.905e-5, 5.799],
        [90, 3.396e-6, 5.382],
        [100, 5.297e-7, 5.877],
        [110, 9.661e-8, 7.263],
        [120, 2.438e-8, 9.473],
        [130, 8.484e-9, 12.636],
        [140, 3.845e-9, 16.149],
        [150, 2.070e-9, 22.523],
        [180, 5.464e-10, 29.740],
        [200, 2.789e-10, 37.105],
        [250, 7.248e-11, 45.546],
        [300, 2.418e-11, 53.628],
        [350, 9.158e-12, 53.298],
        [400, 3.725e-12, 58.515],
        [450, 1.585e-12, 60.828],
        [500, 6.967e-13, 63.822],
        [600, 1.454e-13, 71.835],
        [700, 3.614e-14, 88.667],
        [800, 1.170e-14, 124.64],
        [900, 5.245e-15, 181.05],
        [1000, 3.019e-15, 268.00],
    ]
)
_EXP_BASE_KM = _EXP_TABLE[:, 0]


def exponential_density(altitude_m: float) -> float:
    """Return the density [kg/m^3] of the piecewise exponential atmosphere.

    ``rho = rho0 * exp(-(h - h0) / H)`` within each layer (Vallado table 8-4). Below the
    surface the sea-level layer is extended; above 1000 km the last layer is extended.
    """
    h_km = altitude_m / 1000.0
    i = max(int(np.searchsorted(_EXP_BASE_KM, h_km, side="right")) - 1, 0)
    h0, rho0, scale = _EXP_TABLE[i]
    return float(rho0 * math.exp(-(h_km - h0) / scale))
