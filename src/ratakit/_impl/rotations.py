"""Elementary rotation matrices and constants shared by the frame kernels.

The matrices follow the SOFA/IERS *passive* convention: ``rx(a)`` rotates the coordinate
frame about its x axis by ``a``, so for a fixed vector ``v``, ``rx(a) @ v`` holds the
components of ``v`` in the rotated frame.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

ARCSEC_TO_RAD = math.pi / 648000.0
TWO_PI = 2.0 * math.pi
SECONDS_PER_DAY = 86400.0
SECONDS_PER_JULIAN_CENTURY = 36525.0 * SECONDS_PER_DAY
J2000_JD = 2451545.0


def rx(angle: ArrayLike) -> FloatArray:
    """Return passive rotations about x, shape ``(*angle.shape, 3, 3)``."""
    a = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    out: FloatArray = np.stack([o, z, z, z, c, s, z, -s, c], axis=-1).reshape(*a.shape, 3, 3)
    return out


def ry(angle: ArrayLike) -> FloatArray:
    """Return passive rotations about y, shape ``(*angle.shape, 3, 3)``."""
    a = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    out: FloatArray = np.stack([c, z, -s, z, o, z, s, z, c], axis=-1).reshape(*a.shape, 3, 3)
    return out


def rz(angle: ArrayLike) -> FloatArray:
    """Return passive rotations about z, shape ``(*angle.shape, 3, 3)``."""
    a = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    out: FloatArray = np.stack([c, s, z, -s, c, z, z, z, o], axis=-1).reshape(*a.shape, 3, 3)
    return out


def drz(angle: ArrayLike) -> FloatArray:
    """Return ``d rz(a) / da``, shape ``(*angle.shape, 3, 3)``."""
    a = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    z = np.zeros_like(a)
    out: FloatArray = np.stack([-s, c, z, -c, -s, z, z, z, z], axis=-1).reshape(*a.shape, 3, 3)
    return out
