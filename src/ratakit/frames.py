"""Reference frames and state transformations.

Inertial and Earth-fixed frames (:class:`Frame`):

* ``GCRF``: Geocentric Celestial Reference Frame (the base frame of Ratakit).
* ``EME2000``: mean equator and equinox of J2000 (GCRF rotated by the IAU 2006 frame bias).
* ``MOD``: mean equator and equinox of date (IAU 1976 precession).
* ``TOD``: true equator and equinox of date (adds IAU 1980 nutation).
* ``TEME``: true equator, mean equinox of date, the frame of SGP4 output (Vallado et al. 2006).
* ``ITRF``: International Terrestrial Reference Frame, from the IAU 2006/2000A CIO-based
  transformation with EOP (polar motion, UT1-UTC, LOD and the celestial pole offsets dX, dY).

Local orbital frames (:class:`LocalFrame`) are defined by a reference state and are handled
by :func:`local_rotation`, :func:`to_local` and :func:`from_local`.

Velocities include the rotation-rate terms: ``v_to = R v_from + dR/dt r_from``.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit._impl import iau2006, teme
from ratakit._impl import timescales as ts
from ratakit._impl.constants import EARTH_GM_EGM96_M3S2
from ratakit._impl.eop import tai_minus_utc
from ratakit._impl.rotations import ARCSEC_TO_RAD
from ratakit.data import DataContext, get_data_context
from ratakit.errors import FrameError
from ratakit.time import Epoch, EpochArray

__all__ = [
    "Frame",
    "LocalFrame",
    "from_local",
    "local_rotation",
    "rotation",
    "to_local",
    "transform_states",
]

FloatArray = NDArray[np.float64]

_MJD_AT_CIVIL_J2000 = 51544
_MAS_TO_RAD = 1e-3 * ARCSEC_TO_RAD
_RATE_STEP_S = 60.0
_RATE_STEP_CENTURIES = _RATE_STEP_S / (36525.0 * 86400.0)


class Frame(enum.Enum):
    """Global reference frames."""

    GCRF = "GCRF"
    EME2000 = "EME2000"
    ITRF = "ITRF"
    TEME = "TEME"
    TOD = "TOD"
    MOD = "MOD"


class LocalFrame(enum.Enum):
    """Local orbital frames, defined by a reference position and velocity.

    * ``RTN``: R radial, N along the orbital momentum, T completes (also called ``QSW``).
    * ``TNW``: T along the velocity, W along the orbital momentum, N completes.
    * ``LVLH``: Z toward the Earth (nadir), Y opposite the orbital momentum, X completes
      (along the velocity for circular orbits).
    """

    RTN = "RTN"
    QSW = "RTN"
    TNW = "TNW"
    LVLH = "LVLH"


def _epoch_arrays(epochs: Epoch | EpochArray) -> tuple[ts.IntArray, ts.FloatArray]:
    if isinstance(epochs, Epoch):
        return np.array([epochs.days], dtype=np.int64), np.array([epochs.seconds])
    if isinstance(epochs, EpochArray):
        return np.asarray(epochs.days), np.asarray(epochs.seconds)
    raise FrameError("epochs must be an Epoch or EpochArray")


def _tt_centuries(days: ts.IntArray, secs: ts.FloatArray) -> FloatArray:
    tt_days, tt_secs = ts.tt_from_tai(days, secs)
    out: FloatArray = (tt_days + tt_secs / 86400.0) / 36525.0
    return out


def _classical(
    fn: Callable[[FloatArray], NDArray[np.float64]], t: FloatArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate a slowly varying GCRF-to-X matrix and its rate by central differences."""
    plus = fn(t + _RATE_STEP_CENTURIES)
    minus = fn(t - _RATE_STEP_CENTURIES)
    return fn(t), (plus - minus) / (2.0 * _RATE_STEP_S)


class EarthOrientation(NamedTuple):
    """Components of the GCRF-to-ITRF transformation ``M = W R3(ERA) C`` at a set of epochs.

    Attributes:
        c2i: GCRS-to-CIRS matrices ``C`` ``(N, 3, 3)`` (slowly varying).
        c2i_rate: Their derivatives [1/s].
        era: Earth rotation angle [rad].
        era_rate: dERA/dt [rad/s] including the length-of-day correction.
        pom: Polar-motion matrices ``W`` ``(N, 3, 3)`` (slowly varying).
        ut1_minus_tai_s: UT1-TAI [s].
    """

    c2i: NDArray[np.float64]
    c2i_rate: NDArray[np.float64]
    era: FloatArray
    era_rate: FloatArray
    pom: NDArray[np.float64]
    ut1_minus_tai_s: FloatArray


def earth_orientation(
    days: ts.IntArray, secs: ts.FloatArray, ctx: DataContext, allow_extrapolation: bool = False
) -> EarthOrientation:
    """Return the IAU 2006/2000A CIO-based Earth-orientation components with EOP applied."""
    utc_day, utc_sod = ts.tai_to_utc(days, secs, ctx.leap_seconds, allow_extrapolation)
    # Inside a leap second (sod >= 86400) keep the query on the leap day so TAI-UTC and the
    # interpolated UT1-TAI stay continuous; UT1-TAI changes by ~1e-8 s over that second.
    mjd = _MJD_AT_CIVIL_J2000 + utc_day + np.minimum(utc_sod, 86400.0 - 1e-3) / 86400.0
    eop = ctx.eop_at(mjd)
    dtai = tai_minus_utc(mjd, ctx.leap_seconds)
    ut1_minus_tai = eop.ut1_minus_utc_s - dtai
    ut1_days, ut1_secs = ts.normalize(days, secs + ut1_minus_tai)
    t = _tt_centuries(days, secs)
    x, y, s, dx, dy, ds = iau2006.cip_xys(t)
    x = x + eop.dx_mas * _MAS_TO_RAD
    y = y + eop.dy_mas * _MAS_TO_RAD
    c2i, c2i_rate = iau2006.c2i_with_rate(x, y, s, dx, dy, ds)
    era = iau2006.earth_rotation_angle(ut1_days, ut1_secs)
    era_rate = iau2006.ERA_RATE_RAD_PER_UT1_S * (1.0 - eop.lod_ms * 1e-3 / 86400.0)
    pom = iau2006.polar_motion_matrix(
        eop.xp_arcsec * ARCSEC_TO_RAD, eop.yp_arcsec * ARCSEC_TO_RAD, iau2006.tio_locator(t)
    )
    return EarthOrientation(c2i, c2i_rate, era, era_rate, pom, ut1_minus_tai)


def _itrf_matrices(
    days: ts.IntArray, secs: ts.FloatArray, ctx: DataContext, allow_extrapolation: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """GCRF-to-ITRF matrix and rate: IAU 2006/2000A, CIO based, with EOP."""
    eo = earth_orientation(days, secs, ctx, allow_extrapolation)
    return iau2006.gcrs_to_itrs(eo.c2i, eo.c2i_rate, eo.era, eo.era_rate, eo.pom)


def _from_gcrf(
    frame: Frame,
    days: ts.IntArray,
    secs: ts.FloatArray,
    ctx: DataContext,
    allow_extrapolation: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(R, dR/dt)`` taking GCRF vectors to ``frame``."""
    n = days.size
    if frame is Frame.GCRF:
        return np.broadcast_to(np.eye(3), (n, 3, 3)).copy(), np.zeros((n, 3, 3))
    if frame is Frame.EME2000:
        return np.broadcast_to(teme.frame_bias_matrix(), (n, 3, 3)).copy(), np.zeros((n, 3, 3))
    if frame is Frame.ITRF:
        return _itrf_matrices(days, secs, ctx, allow_extrapolation)
    t = _tt_centuries(days, secs)
    if frame is Frame.MOD:
        return _classical(teme.gcrf_to_mod, t)
    if frame is Frame.TOD:
        return _classical(teme.gcrf_to_tod, t)
    if frame is Frame.TEME:
        return _classical(teme.gcrf_to_teme, t)
    raise FrameError(f"unsupported frame {frame!r}")


def rotation(
    from_frame: Frame,
    to_frame: Frame,
    epochs: Epoch | EpochArray,
    ctx: DataContext | None = None,
    *,
    allow_extrapolation: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return rotation matrices and their time derivatives between two frames.

    Args:
        from_frame: Source frame.
        to_frame: Destination frame.
        epochs: One Epoch or an EpochArray.
        ctx: Data context for leap seconds and EOP (default: the active context).
        allow_extrapolation: Permit UTC-dependent conversions (ITRF) past the leap-second
            table expiry.

    Returns:
        ``(R, Rdot)``, each ``(N, 3, 3)``. For a position ``r``: ``r_to = R @ r_from``.
        For a velocity: ``v_to = R @ v_from + Rdot @ r_from`` [Rdot in 1/s].

    Raises:
        DataError: If EOP is requested before the first tabulated day.
        TimeError: For UTC outside the leap-second table.
    """
    days, secs = _epoch_arrays(epochs)
    context = ctx if ctx is not None else get_data_context()
    n = days.size
    if from_frame is to_frame:
        return np.broadcast_to(np.eye(3), (n, 3, 3)).copy(), np.zeros((n, 3, 3))
    r_to, d_to = _from_gcrf(to_frame, days, secs, context, allow_extrapolation)
    if from_frame is Frame.GCRF:
        return r_to, d_to
    r_from, d_from = _from_gcrf(from_frame, days, secs, context, allow_extrapolation)
    r_from_t = np.swapaxes(r_from, -1, -2)
    rot = r_to @ r_from_t
    rate = d_to @ r_from_t + r_to @ np.swapaxes(d_from, -1, -2)
    return rot, rate


def transform_states(
    pv: ArrayLike,
    epochs: Epoch | EpochArray,
    from_frame: Frame,
    to_frame: Frame,
    ctx: DataContext | None = None,
    *,
    allow_extrapolation: bool = False,
) -> NDArray[np.float64]:
    """Transform position-velocity states between frames, including rotation-rate terms.

    Args:
        pv: States ``(6,)`` or ``(N, 6)`` as ``[x, y, z, vx, vy, vz]`` in m and m/s.
        epochs: A single Epoch (applied to every state) or an EpochArray of length N.
            A single state may be paired with an EpochArray to get ``(M, 6)`` back.
        from_frame: Frame of the input states.
        to_frame: Frame of the output states.
        ctx: Data context (default: the active context).
        allow_extrapolation: See :func:`rotation`.

    Returns:
        States in ``to_frame`` with the same shape as ``pv`` (or ``(M, 6)`` as above).

    Raises:
        FrameError: For invalid shapes or mismatched lengths.
    """
    states = np.asarray(pv, dtype=np.float64)
    single = states.ndim == 1
    states = np.atleast_2d(states)
    if states.ndim != 2 or states.shape[1] != 6:
        raise FrameError("states must have shape (6,) or (N, 6)")
    days, secs = _epoch_arrays(epochs)
    n_states, n_epochs = states.shape[0], days.size
    if n_states != n_epochs and 1 not in (n_states, n_epochs):
        raise FrameError(f"{n_states} states do not match {n_epochs} epochs")
    rot, rate = rotation(from_frame, to_frame, epochs, ctx, allow_extrapolation=allow_extrapolation)
    r_in, v_in = states[:, :3], states[:, 3:]
    r_out = np.einsum("nij,nj->ni", rot, r_in)
    v_out = np.einsum("nij,nj->ni", rot, v_in) + np.einsum("nij,nj->ni", rate, r_in)
    out = np.concatenate([r_out, v_out], axis=1)
    result: NDArray[np.float64] = out[0] if single and n_epochs == 1 else out
    return result


# --------------------------------------------------------------------------------------
# Local orbital frames
# --------------------------------------------------------------------------------------
def _unit(v: FloatArray, what: str) -> FloatArray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm == 0.0):
        raise FrameError(f"cannot build a local frame: {what} is zero")
    out: FloatArray = v / norm
    return out


def local_rotation(
    frame: LocalFrame,
    ref_pv: ArrayLike,
    gm_m3s2: float = EARTH_GM_EGM96_M3S2,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the local-frame rotation and its angular velocity for reference states.

    The angular velocity is that of two-body motion about the central body: for RTN and
    LVLH it is ``(r x v) / |r|^2``, for TNW it follows from the two-body acceleration.
    Perturbing accelerations are not included.

    Args:
        frame: The local frame.
        ref_pv: Reference inertial states ``(N, 6)`` or ``(6,)`` in m and m/s.
        gm_m3s2: Gravitational parameter of the central body [m^3/s^2].

    Returns:
        ``(R, omega)``: ``R`` is ``(N, 3, 3)`` taking inertial vectors to the local frame;
        ``omega`` is ``(N, 3)``, the frame's angular velocity in inertial coordinates [rad/s].

    Raises:
        FrameError: For zero position, velocity or angular momentum.
    """
    pv = np.atleast_2d(np.asarray(ref_pv, dtype=np.float64))
    if pv.shape[1] != 6:
        raise FrameError("reference states must have shape (6,) or (N, 6)")
    r, v = pv[:, :3], pv[:, 3:]
    h = np.cross(r, v)
    r_hat = _unit(r, "position")
    n_hat = _unit(h, "angular momentum")
    t_hat = np.cross(n_hat, r_hat)
    r2 = np.sum(r * r, axis=1, keepdims=True)
    omega_orbit = h / r2
    if frame is LocalFrame.RTN:
        rows = (r_hat, t_hat, n_hat)
        omega = omega_orbit
    elif frame is LocalFrame.LVLH:
        rows = (t_hat, -n_hat, -r_hat)
        omega = omega_orbit
    elif frame is LocalFrame.TNW:
        t_axis = _unit(v, "velocity")
        w_axis = n_hat
        rows = (t_axis, np.cross(w_axis, t_axis), w_axis)
        accel = -gm_m3s2 * r / r2**1.5
        speed = np.linalg.norm(v, axis=1, keepdims=True)
        rate = np.sum(np.cross(t_axis, accel) * w_axis, axis=1, keepdims=True) / speed
        omega = rate * w_axis
    else:
        raise FrameError(f"unsupported local frame {frame!r}")
    return np.stack(rows, axis=1), omega


def to_local(
    frame: LocalFrame,
    ref_pv: ArrayLike,
    pv: ArrayLike,
    gm_m3s2: float = EARTH_GM_EGM96_M3S2,
) -> NDArray[np.float64]:
    """Express inertial states relative to a reference state in a local orbital frame.

    ``r_rel = R (r - r_ref)`` and ``v_rel = R (v - v_ref - omega x (r - r_ref))``, the
    velocity as seen by an observer fixed in the rotating local frame.
    """
    ref = np.atleast_2d(np.asarray(ref_pv, dtype=np.float64))
    states = np.asarray(pv, dtype=np.float64)
    single = states.ndim == 1
    states = np.atleast_2d(states)
    rot, omega = local_rotation(frame, ref, gm_m3s2)
    dr = states[:, :3] - ref[:, :3]
    dv = states[:, 3:] - ref[:, 3:] - np.cross(omega, dr)
    out = np.concatenate(
        [np.einsum("nij,nj->ni", rot, dr), np.einsum("nij,nj->ni", rot, dv)], axis=1
    )
    result: NDArray[np.float64] = out[0] if single else out
    return result


def from_local(
    frame: LocalFrame,
    ref_pv: ArrayLike,
    rel_pv: ArrayLike,
    gm_m3s2: float = EARTH_GM_EGM96_M3S2,
) -> NDArray[np.float64]:
    """Inverse of :func:`to_local`: return inertial states from local-frame relative states."""
    ref = np.atleast_2d(np.asarray(ref_pv, dtype=np.float64))
    rel = np.asarray(rel_pv, dtype=np.float64)
    single = rel.ndim == 1
    rel = np.atleast_2d(rel)
    rot, omega = local_rotation(frame, ref, gm_m3s2)
    rot_t = np.swapaxes(rot, -1, -2)
    dr = np.einsum("nij,nj->ni", rot_t, rel[:, :3])
    dv = np.einsum("nij,nj->ni", rot_t, rel[:, 3:]) + np.cross(omega, dr)
    out = np.concatenate([ref[:, :3] + dr, ref[:, 3:] + dv], axis=1)
    result: NDArray[np.float64] = out[0] if single else out
    return result
