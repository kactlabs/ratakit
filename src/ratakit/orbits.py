"""Orbit states and element sets: Cartesian, Keplerian, equinoctial and circular.

Every orbit object carries its :class:`~ratakit.time.Epoch`, :class:`~ratakit.frames.Frame`
and the central-body gravitational parameter. Element sets describe elliptic orbits
(``0 <= e < 1``) in an inertial frame; hyperbolic and parabolic orbits are propagated from
Cartesian states.

Angles are in radians and normalized to ``[0, 2*pi)`` (the inclination is in ``[0, pi]``).

Singular cases when deriving elements from a Cartesian state:

* circular orbit (``e < 1e-13``): argument of perigee is 0 and the anomaly is the argument of
  latitude;
* equatorial orbit (``sin i < 1e-13``): RAAN is 0 and angles are measured from the x axis;
* both: RAAN and argument of perigee are 0 and the anomaly is the true longitude.

Equinoctial elements are not defined for ``i = pi`` (retrograde equatorial orbits).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ratakit._impl import kepler_solver as ks
from ratakit.bodies import EARTH
from ratakit.data import DataContext
from ratakit.errors import OrbitError
from ratakit.frames import Frame, transform_states
from ratakit.time import Epoch, EpochArray

__all__ = [
    "AnomalyType",
    "Circular",
    "Equinoctial",
    "Keplerian",
    "State",
    "StateArray",
]

_INERTIAL_FRAMES = frozenset({Frame.GCRF, Frame.EME2000, Frame.TEME, Frame.TOD, Frame.MOD})
_RETROGRADE_LIMIT = math.pi - 1e-9


class AnomalyType(enum.Enum):
    """Which anomaly an element set carries."""

    TRUE = "true"
    MEAN = "mean"
    ECCENTRIC = "eccentric"


def _require_inertial(frame: Frame) -> None:
    if frame not in _INERTIAL_FRAMES:
        raise OrbitError(f"orbital elements need an inertial frame, not {frame.value}")


def _wrap(angle: float) -> float:
    return float(ks.wrap_2pi(angle))


def _convert_anomaly(value: float, e: float, src: AnomalyType, dst: AnomalyType) -> float:
    """Convert an anomaly between true, mean and eccentric, using the true anomaly as pivot."""
    if src is dst:
        return _wrap(value)
    if src is AnomalyType.TRUE:
        nu = value
    elif src is AnomalyType.MEAN:
        nu = float(ks.mean_to_true(value, e))
    else:
        nu = float(ks.eccentric_to_true(value, e))
    if dst is AnomalyType.TRUE:
        return _wrap(nu)
    if dst is AnomalyType.MEAN:
        return float(ks.true_to_mean(nu, e))
    return float(ks.true_to_eccentric(nu, e))


def _validate_common(a_m: float, e: float, gm: float, frame: Frame) -> None:
    if not (math.isfinite(a_m) and a_m > 0.0):
        raise OrbitError("semi-major axis must be positive and finite (elliptic orbit)")
    if not (math.isfinite(e) and 0.0 <= e < 1.0):
        raise OrbitError("eccentricity must satisfy 0 <= e < 1 (elliptic orbit)")
    if not (math.isfinite(gm) and gm > 0.0):
        raise OrbitError("gravitational parameter must be positive")
    _require_inertial(frame)


@dataclass(frozen=True, eq=False)
class State:
    """A Cartesian position-velocity state.

    Attributes:
        epoch: Time of the state.
        frame: Frame of ``pv``.
        pv: ``[x, y, z, vx, vy, vz]`` in m and m/s, shape ``(6,)``.
        gm_m3s2: Gravitational parameter of the central body (default Earth, EGM96).
    """

    epoch: Epoch
    frame: Frame
    pv: NDArray[np.float64]
    gm_m3s2: float = EARTH.gm_m3s2

    def __post_init__(self) -> None:
        """Validate and freeze the vector."""
        pv = np.array(self.pv, dtype=np.float64)
        if pv.shape != (6,) or not np.all(np.isfinite(pv)):
            raise OrbitError("pv must be 6 finite numbers: [x, y, z, vx, vy, vz]")
        if not (math.isfinite(self.gm_m3s2) and self.gm_m3s2 > 0.0):
            raise OrbitError("gravitational parameter must be positive")
        pv.flags.writeable = False
        object.__setattr__(self, "pv", pv)

    @property
    def position_m(self) -> NDArray[np.float64]:
        """Position ``(3,)`` [m]."""
        out: NDArray[np.float64] = self.pv[:3]
        return out

    @property
    def velocity_mps(self) -> NDArray[np.float64]:
        """Velocity ``(3,)`` [m/s]."""
        out: NDArray[np.float64] = self.pv[3:]
        return out

    def to_frame(self, frame: Frame, ctx: DataContext | None = None) -> State:
        """Return the state expressed in another frame (velocity includes rotation terms)."""
        pv = transform_states(self.pv, self.epoch, self.frame, frame, ctx)
        return State(self.epoch, frame, pv, self.gm_m3s2)

    def to_keplerian(self, anomaly_type: AnomalyType = AnomalyType.TRUE) -> Keplerian:
        """Convert to Keplerian elements.

        Raises:
            OrbitError: For non-inertial frames or non-elliptic states.
        """
        return Keplerian.from_state(self, anomaly_type)

    def to_equinoctial(self, anomaly_type: AnomalyType = AnomalyType.TRUE) -> Equinoctial:
        """Convert to equinoctial elements."""
        return Equinoctial.from_keplerian(self.to_keplerian(anomaly_type))

    def to_circular(self, anomaly_type: AnomalyType = AnomalyType.TRUE) -> Circular:
        """Convert to circular elements."""
        return Circular.from_keplerian(self.to_keplerian(anomaly_type))


@dataclass(frozen=True, eq=False)
class StateArray:
    """Many states in one frame: epochs ``(N,)`` and ``pv`` ``(N, 6)``."""

    epochs: EpochArray
    frame: Frame
    pv: NDArray[np.float64]
    gm_m3s2: float = EARTH.gm_m3s2

    def __post_init__(self) -> None:
        """Validate shapes and freeze the array."""
        pv = np.array(self.pv, dtype=np.float64)
        if pv.ndim != 2 or pv.shape != (len(self.epochs), 6) or not np.all(np.isfinite(pv)):
            raise OrbitError("pv must be finite with shape (N, 6) matching the epochs")
        if not (math.isfinite(self.gm_m3s2) and self.gm_m3s2 > 0.0):
            raise OrbitError("gravitational parameter must be positive")
        pv.flags.writeable = False
        object.__setattr__(self, "pv", pv)

    def __len__(self) -> int:
        """Return the number of states."""
        return len(self.epochs)

    def __getitem__(self, index: int | slice) -> State | StateArray:
        """Return one State for an integer index, or a StateArray for a slice."""
        if isinstance(index, int):
            return State(self.epochs[index], self.frame, self.pv[index], self.gm_m3s2)
        return StateArray(self.epochs[index], self.frame, self.pv[index], self.gm_m3s2)

    def to_frame(self, frame: Frame, ctx: DataContext | None = None) -> StateArray:
        """Return the states expressed in another frame."""
        pv = transform_states(self.pv, self.epochs, self.frame, frame, ctx)
        return StateArray(self.epochs, frame, pv, self.gm_m3s2)


@dataclass(frozen=True)
class Keplerian:
    """Classical (Keplerian) elements of an elliptic orbit.

    Attributes:
        a_m: Semi-major axis [m].
        e: Eccentricity, ``0 <= e < 1``.
        i_rad: Inclination [rad], ``0 <= i <= pi``.
        raan_rad: Right ascension of the ascending node [rad].
        argp_rad: Argument of perigee [rad].
        anomaly_rad: The anomaly of kind ``anomaly_type`` [rad].
        anomaly_type: True, mean or eccentric anomaly.
        epoch: Epoch of the elements.
        frame: Inertial frame of the elements.
        gm_m3s2: Gravitational parameter of the central body.
    """

    a_m: float
    e: float
    i_rad: float
    raan_rad: float
    argp_rad: float
    anomaly_rad: float
    anomaly_type: AnomalyType
    epoch: Epoch
    frame: Frame
    gm_m3s2: float = EARTH.gm_m3s2

    def __post_init__(self) -> None:
        """Validate the elements and normalize angles to ``[0, 2*pi)``."""
        _validate_common(self.a_m, self.e, self.gm_m3s2, self.frame)
        angles = (self.i_rad, self.raan_rad, self.argp_rad, self.anomaly_rad)
        if not all(math.isfinite(x) for x in angles):
            raise OrbitError("angles must be finite")
        if not 0.0 <= self.i_rad <= math.pi:
            raise OrbitError("inclination must be within [0, pi]")
        for name in ("raan_rad", "argp_rad", "anomaly_rad"):
            object.__setattr__(self, name, _wrap(getattr(self, name)))

    @classmethod
    def from_km_deg(
        cls,
        a_km: float,
        e: float,
        inc_deg: float,
        raan_deg: float,
        argp_deg: float,
        anomaly_deg: float,
        *,
        epoch: Epoch,
        frame: Frame = Frame.GCRF,
        anomaly_type: AnomalyType = AnomalyType.MEAN,
        gm_m3s2: float = EARTH.gm_m3s2,
    ) -> Keplerian:
        """Create from kilometres and degrees."""
        return cls(
            a_km * 1e3,
            e,
            math.radians(inc_deg),
            math.radians(raan_deg),
            math.radians(argp_deg),
            math.radians(anomaly_deg),
            anomaly_type,
            epoch,
            frame,
            gm_m3s2,
        )

    @classmethod
    def from_state(cls, state: State, anomaly_type: AnomalyType = AnomalyType.TRUE) -> Keplerian:
        """Create from a Cartesian state (see the module docstring for singular cases)."""
        _require_inertial(state.frame)
        a, e, inc, raan, argp, nu = (
            float(x) for x in ks.cartesian_to_keplerian(state.pv, state.gm_m3s2)
        )
        anomaly = _convert_anomaly(nu, e, AnomalyType.TRUE, anomaly_type)
        return cls(
            a, e, inc, raan, argp, anomaly, anomaly_type, state.epoch, state.frame, state.gm_m3s2
        )

    def with_anomaly_type(self, anomaly_type: AnomalyType) -> Keplerian:
        """Return the same orbit with the anomaly expressed as ``anomaly_type``."""
        anomaly = _convert_anomaly(self.anomaly_rad, self.e, self.anomaly_type, anomaly_type)
        return Keplerian(
            self.a_m, self.e, self.i_rad, self.raan_rad, self.argp_rad, anomaly, anomaly_type,
            self.epoch, self.frame, self.gm_m3s2,
        )  # fmt: skip

    @property
    def true_anomaly_rad(self) -> float:
        """True anomaly [rad]."""
        return _convert_anomaly(self.anomaly_rad, self.e, self.anomaly_type, AnomalyType.TRUE)

    @property
    def mean_anomaly_rad(self) -> float:
        """Mean anomaly [rad]."""
        return _convert_anomaly(self.anomaly_rad, self.e, self.anomaly_type, AnomalyType.MEAN)

    @property
    def eccentric_anomaly_rad(self) -> float:
        """Eccentric anomaly [rad]."""
        return _convert_anomaly(self.anomaly_rad, self.e, self.anomaly_type, AnomalyType.ECCENTRIC)

    @property
    def mean_motion_rad_s(self) -> float:
        """Mean motion ``sqrt(GM / a^3)`` [rad/s]."""
        return math.sqrt(self.gm_m3s2 / self.a_m**3)

    @property
    def period_s(self) -> float:
        """Orbital period [s]."""
        return 2.0 * math.pi / self.mean_motion_rad_s

    def to_state(self) -> State:
        """Convert to a Cartesian state."""
        pv = ks.keplerian_to_cartesian(
            self.a_m, self.e, self.i_rad, self.raan_rad, self.argp_rad,
            self.true_anomaly_rad, self.gm_m3s2,
        )  # fmt: skip
        return State(self.epoch, self.frame, pv, self.gm_m3s2)


@dataclass(frozen=True)
class Equinoctial:
    """Equinoctial elements, regular for circular and equatorial orbits.

    ``ex = e cos(argp + raan)``, ``ey = e sin(argp + raan)``,
    ``hx = tan(i/2) cos(raan)``, ``hy = tan(i/2) sin(raan)`` and the longitude
    ``l = anomaly + argp + raan`` of kind ``anomaly_type``.

    Attributes:
        a_m: Semi-major axis [m].
        ex: Eccentricity vector x component.
        ey: Eccentricity vector y component.
        hx: Inclination vector x component.
        hy: Inclination vector y component.
        longitude_rad: Longitude of the chosen anomaly kind [rad].
        anomaly_type: True, mean or eccentric longitude.
        epoch: Epoch of the elements.
        frame: Inertial frame of the elements.
        gm_m3s2: Gravitational parameter of the central body.
    """

    a_m: float
    ex: float
    ey: float
    hx: float
    hy: float
    longitude_rad: float
    anomaly_type: AnomalyType
    epoch: Epoch
    frame: Frame
    gm_m3s2: float = EARTH.gm_m3s2

    def __post_init__(self) -> None:
        """Validate the elements and normalize the longitude."""
        if not all(
            math.isfinite(x) for x in (self.ex, self.ey, self.hx, self.hy, self.longitude_rad)
        ):
            raise OrbitError("equinoctial elements must be finite")
        _validate_common(self.a_m, math.hypot(self.ex, self.ey), self.gm_m3s2, self.frame)
        object.__setattr__(self, "longitude_rad", _wrap(self.longitude_rad))

    @classmethod
    def from_keplerian(cls, k: Keplerian) -> Equinoctial:
        """Create from Keplerian elements.

        Raises:
            OrbitError: For ``i = pi`` (retrograde equatorial), where ``hx, hy`` are infinite.
        """
        if k.i_rad > _RETROGRADE_LIMIT:
            raise OrbitError("equinoctial elements are undefined for i = pi")
        w_plus_o = k.argp_rad + k.raan_rad
        tan_half = math.tan(0.5 * k.i_rad)
        return cls(
            k.a_m,
            k.e * math.cos(w_plus_o),
            k.e * math.sin(w_plus_o),
            tan_half * math.cos(k.raan_rad),
            tan_half * math.sin(k.raan_rad),
            k.anomaly_rad + w_plus_o,
            k.anomaly_type,
            k.epoch,
            k.frame,
            k.gm_m3s2,
        )

    def to_keplerian(self) -> Keplerian:
        """Convert to Keplerian elements (``argp = -raan`` when the orbit is circular)."""
        e = math.hypot(self.ex, self.ey)
        raan = math.atan2(self.hy, self.hx)
        w_plus_o = math.atan2(self.ey, self.ex)
        return Keplerian(
            self.a_m,
            e,
            2.0 * math.atan(math.hypot(self.hx, self.hy)),
            raan,
            w_plus_o - raan,
            self.longitude_rad - w_plus_o,
            self.anomaly_type,
            self.epoch,
            self.frame,
            self.gm_m3s2,
        )

    def to_state(self) -> State:
        """Convert to a Cartesian state."""
        return self.to_keplerian().to_state()

    def with_anomaly_type(self, anomaly_type: AnomalyType) -> Equinoctial:
        """Return the same orbit with another anomaly kind in the longitude."""
        return Equinoctial.from_keplerian(self.to_keplerian().with_anomaly_type(anomaly_type))


@dataclass(frozen=True)
class Circular:
    """Circular elements, regular for ``e = 0``.

    ``ex = e cos(argp)``, ``ey = e sin(argp)`` and the argument of latitude
    ``alpha = argp + anomaly`` of kind ``anomaly_type``.

    Attributes:
        a_m: Semi-major axis [m].
        ex: Eccentricity vector x component.
        ey: Eccentricity vector y component.
        i_rad: Inclination [rad].
        raan_rad: Right ascension of the ascending node [rad].
        alpha_rad: Argument of latitude of the chosen anomaly kind [rad].
        anomaly_type: True, mean or eccentric latitude argument.
        epoch: Epoch of the elements.
        frame: Inertial frame of the elements.
        gm_m3s2: Gravitational parameter of the central body.
    """

    a_m: float
    ex: float
    ey: float
    i_rad: float
    raan_rad: float
    alpha_rad: float
    anomaly_type: AnomalyType
    epoch: Epoch
    frame: Frame
    gm_m3s2: float = EARTH.gm_m3s2

    def __post_init__(self) -> None:
        """Validate the elements and normalize angles."""
        finite = (self.ex, self.ey, self.i_rad, self.raan_rad, self.alpha_rad)
        if not all(math.isfinite(x) for x in finite):
            raise OrbitError("circular elements must be finite")
        _validate_common(self.a_m, math.hypot(self.ex, self.ey), self.gm_m3s2, self.frame)
        if not 0.0 <= self.i_rad <= math.pi:
            raise OrbitError("inclination must be within [0, pi]")
        object.__setattr__(self, "raan_rad", _wrap(self.raan_rad))
        object.__setattr__(self, "alpha_rad", _wrap(self.alpha_rad))

    @classmethod
    def from_keplerian(cls, k: Keplerian) -> Circular:
        """Create from Keplerian elements."""
        return cls(
            k.a_m,
            k.e * math.cos(k.argp_rad),
            k.e * math.sin(k.argp_rad),
            k.i_rad,
            k.raan_rad,
            k.argp_rad + k.anomaly_rad,
            k.anomaly_type,
            k.epoch,
            k.frame,
            k.gm_m3s2,
        )

    def to_keplerian(self) -> Keplerian:
        """Convert to Keplerian elements (``argp = 0`` when the orbit is circular)."""
        argp = math.atan2(self.ey, self.ex)
        return Keplerian(
            self.a_m,
            math.hypot(self.ex, self.ey),
            self.i_rad,
            self.raan_rad,
            argp,
            self.alpha_rad - argp,
            self.anomaly_type,
            self.epoch,
            self.frame,
            self.gm_m3s2,
        )

    def to_state(self) -> State:
        """Convert to a Cartesian state."""
        return self.to_keplerian().to_state()

    def with_anomaly_type(self, anomaly_type: AnomalyType) -> Circular:
        """Return the same orbit with another anomaly kind in the latitude argument."""
        return Circular.from_keplerian(self.to_keplerian().with_anomaly_type(anomaly_type))
