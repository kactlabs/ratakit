"""Classical equinox-based frames: EME2000 bias, IAU 1976 precession, IAU 1980 nutation, TEME.

References: Vallado, Crawford, Hujsak and Kelso, "Revisiting Spacetrack Report #3" (AIAA
2006-6753); Vallado, "Fundamentals of Astrodynamics and Applications" 4th ed. section 3.7;
Lieske et al. (1977) for precession; Wahr / Seidelmann (1982) for the 1980 nutation series.
``t`` is TT Julian centuries since J2000. All matrices are GCRF-side-first rotations of
column vectors (``r_to = M @ r_from``).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit._impl.nutation_2000a import nutation_1980_table
from ratakit._impl.rotations import ARCSEC_TO_RAD, TWO_PI, rx, ry, rz

FloatArray = NDArray[np.float64]

# IAU 2006 frame-bias angles at J2000 (Fukushima-Williams, SOFA iauPfw06 at t = 0), arcsec.
_GAMMA_BAR_0 = -0.052928
_PHI_BAR_0 = 84381.412819
_PSI_BAR_0 = -0.041775
_EPS_A_0 = 84381.406

# IAU 1980 fundamental arguments, arcseconds (constant, linear incl. whole turns, t^2, t^3).
_TURN = 1296000.0
_ARGS_1980 = (
    (485866.733, 715922.633 + 1325 * _TURN, 31.310, 0.064),  # l
    (1287099.804, 1292581.224 + 99 * _TURN, -0.577, -0.012),  # l'
    (335778.877, 295263.137 + 1342 * _TURN, -13.257, 0.011),  # F
    (1072261.307, 1105601.328 + 1236 * _TURN, -6.891, 0.019),  # D
    (450160.280, -(482890.539 + 5 * _TURN), 7.455, 0.008),  # Omega
)


def _cubic(c: tuple[float, float, float, float], t: FloatArray) -> FloatArray:
    out: FloatArray = c[0] + t * (c[1] + t * (c[2] + t * c[3]))
    return out


def frame_bias_matrix() -> NDArray[np.float64]:
    """GCRF-to-EME2000 bias matrix ``R1(-eps_A) R3(-psi_bar) R1(phi_bar) R3(gamma_bar)`` at J2000.

    IAU 2006 Fukushima-Williams angles (IERS Conventions 2010 eq. 5.21 at t = 0).
    """
    a = ARCSEC_TO_RAD
    out: NDArray[np.float64] = (
        rx(-_EPS_A_0 * a) @ rz(-_PSI_BAR_0 * a) @ rx(_PHI_BAR_0 * a) @ rz(_GAMMA_BAR_0 * a)
    )
    return out


def precession_matrix_1976(t: ArrayLike) -> NDArray[np.float64]:
    """EME2000-to-MOD matrix ``R3(-z) R2(theta) R3(-zeta)`` (Lieske et al. 1977).

    Returns:
        Array ``(N, 3, 3)`` for the epochs ``t``.
    """
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    a = ARCSEC_TO_RAD
    zeta = (2306.2181 * tt + 0.30188 * tt**2 + 0.017998 * tt**3) * a
    z = (2306.2181 * tt + 1.09468 * tt**2 + 0.018203 * tt**3) * a
    theta = (2004.3109 * tt - 0.42665 * tt**2 - 0.041833 * tt**3) * a
    out: NDArray[np.float64] = rz(-z) @ ry(theta) @ rz(-zeta)
    return out


def mean_obliquity_1980(t: ArrayLike) -> FloatArray:
    """Mean obliquity of the ecliptic [rad], IAU 1980: 84381.448 - 46.8150 t - ... arcsec."""
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    out: FloatArray = _cubic((84381.448, -46.8150, -0.00059, 0.001813), tt) * ARCSEC_TO_RAD
    return out


def nutation_1980(t: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Nutation in longitude and obliquity ``(dpsi, deps)`` [rad], IAU 1980 theory (106 terms)."""
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    table = nutation_1980_table()
    args = np.stack(
        [np.mod(_cubic(c, tt) * ARCSEC_TO_RAD, TWO_PI) for c in _ARGS_1980],
        axis=-1,
    )
    phi = args @ table.multipliers.T
    tcol = tt[:, None]
    dpsi = np.sum((table.sp + table.spt * tcol) * np.sin(phi), axis=1)
    deps = np.sum((table.ce + table.cet * tcol) * np.cos(phi), axis=1)
    scale = 1e-4 * ARCSEC_TO_RAD  # table unit is 0.1 milliarcsecond
    return dpsi * scale, deps * scale


def nutation_matrix_1980(
    t: ArrayLike, ddpsi: float = 0.0, ddeps: float = 0.0
) -> NDArray[np.float64]:
    """MOD-to-TOD matrix ``R1(-eps) R3(-dpsi) R1(eps_mean)`` (Vallado eq. 3-82).

    Args:
        t: TT Julian centuries since J2000.
        ddpsi: Optional correction to the nutation in longitude [rad] (EOP dPsi).
        ddeps: Optional correction to the nutation in obliquity [rad] (EOP dEps).
    """
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    eps0 = mean_obliquity_1980(tt)
    dpsi, deps = nutation_1980(tt)
    dpsi = dpsi + ddpsi
    deps = deps + ddeps
    out: NDArray[np.float64] = rx(-(eps0 + deps)) @ rz(-dpsi) @ rx(eps0)
    return out


def equation_of_equinoxes_1982(t: ArrayLike) -> FloatArray:
    """Equation of the equinoxes ``dpsi * cos(eps_mean)`` [rad], without kinematic terms.

    Vallado et al. (2006) use this form for TEME, matching the SGP4 definition.
    """
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    dpsi, _ = nutation_1980(tt)
    out: FloatArray = dpsi * np.cos(mean_obliquity_1980(tt))
    return out


def gcrf_to_mod(t: ArrayLike) -> NDArray[np.float64]:
    """GCRF-to-MOD matrix: bias then IAU 1976 precession."""
    out: NDArray[np.float64] = precession_matrix_1976(t) @ frame_bias_matrix()
    return out


def gcrf_to_tod(t: ArrayLike, ddpsi: float = 0.0, ddeps: float = 0.0) -> NDArray[np.float64]:
    """GCRF-to-TOD matrix: bias, IAU 1976 precession, IAU 1980 nutation."""
    out: NDArray[np.float64] = nutation_matrix_1980(t, ddpsi, ddeps) @ gcrf_to_mod(t)
    return out


def gcrf_to_teme(t: ArrayLike, ddpsi: float = 0.0, ddeps: float = 0.0) -> NDArray[np.float64]:
    """GCRF-to-TEME matrix: ``R3(EqE)`` applied after the GCRF-to-TOD matrix."""
    eqe = equation_of_equinoxes_1982(t)
    out: NDArray[np.float64] = rz(eqe) @ gcrf_to_tod(t, ddpsi, ddeps)
    return out
