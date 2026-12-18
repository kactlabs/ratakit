"""Force models for numerical propagation.

A force model returns the acceleration [m/s^2] of a spacecraft in GCRF. Models do not compute
frame rotations or ephemerides themselves: they read them from a :class:`ForceEnvironment`,
which tabulates the Earth orientation and the Sun and Moon positions once for the whole
propagation span and interpolates them (cubic splines, 15-minute nodes), so every force
evaluation is cheap.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from ratakit._impl import atmosphere
from ratakit._impl.gravity import GravityField, HarmonicEvaluator, load_egm96, parse_gfc
from ratakit._impl.iau2006 import ERA_RATE_RAD_PER_UT1_S
from ratakit._impl.shadow import shadow_angles, sunlight_fraction
from ratakit.bodies import ASTRONOMICAL_UNIT_M, EARTH, MOON, SUN, moon_position, sun_position
from ratakit.data import DataContext, get_data_context
from ratakit.errors import DataError, PropagationError
from ratakit.frames import Frame, earth_orientation
from ratakit.time import Epoch, EpochArray

__all__ = [
    "Drag",
    "ForceEnvironment",
    "ForceModel",
    "HarmonicGravity",
    "PointMassGravity",
    "SolarRadiationPressure",
    "ThirdBody",
]

FloatArray = NDArray[np.float64]

_NODE_STEP_S = 900.0
_PAD_NODES = 3
#: Solar radiation pressure at 1 AU [N/m^2]: a solar flux of 1367 W/m^2 divided by the speed of
#: light, rounded as in Montenbruck and Gill and as the default of Orekit's SolarRadiationPressure.
SOLAR_PRESSURE_1AU = 4.56e-6
_TWO_PI = 2.0 * math.pi
_ERA_OFFSET_TURNS = 0.7790572732640
_ERA_RATE_TURNS_PER_DAY = 0.00273781191135448


class EnvironmentState:
    """The environment at one instant ``t`` (seconds since the propagation start).

    Attributes are computed on first use and cached, so forces that need the same quantity do not
    repeat the work.
    """

    __slots__ = ("_row", "_rot", "_env", "t")

    def __init__(self, env: ForceEnvironment, t: float, row: FloatArray) -> None:
        """Hold the interpolated node data for time ``t``."""
        self._env = env
        self.t = t
        self._row = row
        self._rot: FloatArray | None = None

    @property
    def rotation(self) -> FloatArray:
        """GCRF-to-ITRF rotation matrix ``(3, 3)``."""
        if self._rot is None:
            row = self._row
            c2i = row[0:9].reshape(3, 3)
            pom = row[9:18].reshape(3, 3)
            ut1_minus_tai = row[18]
            env = self._env
            f = (env.start_seconds + self.t + ut1_minus_tai) / 86400.0
            turns = (f + _ERA_OFFSET_TURNS + _ERA_RATE_TURNS_PER_DAY * (env.start_days + f)) % 1.0
            angle = _TWO_PI * turns
            cs, sn = math.cos(angle), math.sin(angle)
            era = np.array([[cs, sn, 0.0], [-sn, cs, 0.0], [0.0, 0.0, 1.0]])
            self._rot = pom @ era @ c2i
        return self._rot

    @property
    def sun(self) -> FloatArray:
        """Geocentric Sun position in GCRF [m]."""
        out: FloatArray = self._row[19:22]
        return out

    @property
    def moon(self) -> FloatArray:
        """Geocentric Moon position in GCRF [m]."""
        out: FloatArray = self._row[22:25]
        return out

    @property
    def earth_rotation_vector(self) -> FloatArray:
        """Angular velocity of the Earth in GCRF [rad/s]."""
        out: FloatArray = self.rotation.T @ np.array([0.0, 0.0, ERA_RATE_RAD_PER_UT1_S])
        return out


class ForceEnvironment:
    """Earth orientation and Sun/Moon positions tabulated over a propagation span.

    Args:
        start: Epoch that ``t = 0`` refers to.
        t_min_s: Earliest time needed, in seconds relative to ``start``.
        t_max_s: Latest time needed, in seconds relative to ``start``.
        ctx: Data context (leap seconds and EOP); default: the active context.
    """

    def __init__(
        self,
        start: Epoch,
        t_min_s: float,
        t_max_s: float,
        ctx: DataContext | None = None,
        allow_extrapolation: bool = False,
    ) -> None:
        """Tabulate the environment on 15-minute nodes covering the span."""
        context = ctx if ctx is not None else get_data_context()
        self.start = start
        self.start_days = float(start.days)
        self.start_seconds = float(start.seconds)
        lo = math.floor(min(t_min_s, 0.0) / _NODE_STEP_S) - _PAD_NODES
        hi = math.ceil(max(t_max_s, 0.0) / _NODE_STEP_S) + _PAD_NODES
        nodes = np.arange(lo, hi + 1, dtype=np.float64) * _NODE_STEP_S
        epochs = EpochArray(np.full(nodes.shape, start.days, dtype=np.int64), start.seconds + nodes)
        eo = earth_orientation(
            np.asarray(epochs.days), np.asarray(epochs.seconds), context, allow_extrapolation
        )
        table = np.concatenate(
            [
                eo.c2i.reshape(-1, 9),
                eo.pom.reshape(-1, 9),
                eo.ut1_minus_tai_s[:, None],
                sun_position(epochs, Frame.GCRF),
                moon_position(epochs, Frame.GCRF),
            ],
            axis=1,
        )
        self._spline = CubicSpline(nodes, table, axis=0)
        self.t_min = float(nodes[0])
        self.t_max = float(nodes[-1])
        self.ctx = context

    def at(self, t: float) -> EnvironmentState:
        """Return the environment at ``t`` seconds after ``start``.

        Raises:
            PropagationError: If ``t`` is outside the tabulated span.
        """
        if not self.t_min <= t <= self.t_max:
            raise PropagationError(f"time {t} s is outside the tabulated environment span")
        return EnvironmentState(self, t, self._spline(t))


class ForceModel(Protocol):
    """A contribution to the spacecraft acceleration.

    A force whose acceleration has a kink or jump at certain states (for example the shadow
    boundaries of solar radiation pressure) may also define ``event_functions()``, returning
    functions ``g(env, r_gcrf)`` that change sign at those states. The numerical propagator then
    restarts the integration at each sign change, so that no step straddles the discontinuity.
    """

    def acceleration(
        self, env: EnvironmentState, r_gcrf: FloatArray, v_gcrf: FloatArray
    ) -> FloatArray:
        """Return the acceleration [m/s^2] in GCRF for position [m] and velocity [m/s]."""
        ...


@dataclass(frozen=True)
class PointMassGravity:
    """Central-body point-mass gravity ``-GM r / |r|^3``.

    Attributes:
        gm_m3s2: Gravitational parameter [m^3/s^2] (default Earth, EGM96).
    """

    gm_m3s2: float = EARTH.gm_m3s2

    def acceleration(
        self, env: EnvironmentState, r_gcrf: FloatArray, v_gcrf: FloatArray
    ) -> FloatArray:
        """Return the point-mass acceleration."""
        r = float(np.sqrt(r_gcrf @ r_gcrf))
        out: FloatArray = -self.gm_m3s2 / r**3 * r_gcrf
        return out


class HarmonicGravity:
    """Spherical-harmonic Earth gravity (includes the central term).

    Fully normalized coefficients are evaluated with the Holmes-Featherstone recursion in the
    Earth-fixed frame (ITRF). Tidal and relativistic corrections are not included.

    Args:
        degree: Maximum degree.
        order: Maximum order (default: equal to ``degree``).
        field: ``"EGM96"`` for the bundled field (degree and order up to 70), a path to an ICGEM
            ``.gfc`` file, or a :class:`~ratakit._impl.gravity.GravityField`.

    Raises:
        DataError: If the field cannot be read or has less than the requested degree or order.
    """

    def __init__(
        self,
        degree: int = 20,
        order: int | None = None,
        field: str | Path | GravityField = "EGM96",
    ) -> None:
        """Load and truncate the field and prepare the evaluator."""
        order = degree if order is None else order
        if isinstance(field, GravityField):
            full = field
        elif str(field).upper() == "EGM96":
            full = load_egm96()
        else:
            path = Path(field)
            try:
                full = parse_gfc(
                    path.read_text(encoding="ascii"), max_degree=degree, name=path.stem
                )
            except (OSError, UnicodeDecodeError) as exc:
                raise DataError(f"cannot read gravity field {path}: {exc}") from exc
        self.field = full.truncated(degree, order)
        self._evaluator = HarmonicEvaluator(self.field)

    def acceleration(
        self, env: EnvironmentState, r_gcrf: FloatArray, v_gcrf: FloatArray
    ) -> FloatArray:
        """Return the acceleration, rotated back from the Earth-fixed frame to GCRF."""
        rot = env.rotation
        a_fixed = self._evaluator.acceleration(rot @ r_gcrf)
        out: FloatArray = rot.T @ a_fixed
        return out


class Drag:
    """Atmospheric drag with a cannonball (constant area and drag coefficient).

    ``a = -0.5 * rho * Cd * A / m * |v_rel| * v_rel`` with ``v_rel`` the velocity relative to an
    atmosphere that co-rotates with the Earth.

    Args:
        area_m2: Cross-section [m^2].
        cd: Drag coefficient.
        mass_kg: Mass [kg].
        model: ``"harris_priester"`` (100-1000 km, diurnal bulge following the Sun) or
            ``"exponential"`` (piecewise exponential, 0-1000 km and extended above).
        n: Cosine exponent of the Harris-Priester diurnal bulge (2 for low, 6 for polar orbits).
    """

    def __init__(
        self,
        area_m2: float,
        cd: float,
        mass_kg: float,
        model: Literal["harris_priester", "exponential"] = "harris_priester",
        n: float = 4.0,
    ) -> None:
        """Validate and store the spacecraft and model parameters."""
        if not (area_m2 > 0 and cd > 0 and mass_kg > 0):
            raise PropagationError("drag area, coefficient and mass must be positive")
        if model not in ("harris_priester", "exponential"):
            raise PropagationError(f"unknown atmosphere model {model!r}")
        if not 2.0 <= n <= 6.0:
            raise PropagationError("Harris-Priester exponent n must be between 2 and 6")
        self.area_m2, self.cd, self.mass_kg = area_m2, cd, mass_kg
        self.model = model
        self.n = n

    def density(self, env: EnvironmentState, r_gcrf: FloatArray) -> float:
        """Return the atmospheric density [kg/m^3] at the position.

        The altitude is the distance above the WGS84 ellipsoid measured along the geocentric
        direction, ``r - a sqrt((1 - e^2) / (1 - e^2 cos^2 phi))``.
        """
        r_fixed = env.rotation @ r_gcrf
        radius = float(np.linalg.norm(r_fixed))
        # Height above the ellipsoid along the geocentric direction (the approximation used by
        # Orekit's HarrisPriester; it differs from the geodetic altitude by about a metre).
        sin_lat = float(r_fixed[2]) / radius
        e2 = EARTH.flattening * (2.0 - EARTH.flattening)
        altitude = radius - EARTH.eq_radius_m * math.sqrt(
            (1.0 - e2) / (1.0 - e2 * (1.0 - sin_lat**2))
        )
        if self.model == "exponential":
            return atmosphere.exponential_density(altitude)
        sun_fixed = env.rotation @ env.sun
        lag_c, lag_s = math.cos(atmosphere.HP_LAG_RAD), math.sin(atmosphere.HP_LAG_RAD)
        bulge = np.array(
            [
                sun_fixed[0] * lag_c - sun_fixed[1] * lag_s,
                sun_fixed[0] * lag_s + sun_fixed[1] * lag_c,
                sun_fixed[2],
            ]
        )
        cos_psi = float(bulge @ r_fixed) / (
            float(np.linalg.norm(bulge)) * float(np.linalg.norm(r_fixed))
        )
        return atmosphere.harris_priester_density(float(altitude), cos_psi, self.n)

    def acceleration(
        self, env: EnvironmentState, r_gcrf: FloatArray, v_gcrf: FloatArray
    ) -> FloatArray:
        """Return the drag acceleration."""
        v_rel = v_gcrf - np.cross(env.earth_rotation_vector, r_gcrf)
        speed = float(np.linalg.norm(v_rel))
        factor = -0.5 * self.density(env, r_gcrf) * self.cd * self.area_m2 / self.mass_kg * speed
        out: FloatArray = factor * v_rel
        return out


class SolarRadiationPressure:
    """Solar radiation pressure on a cannonball spacecraft, with Earth shadow.

    ``a = nu * P0 * Cr * (A / m) * (AU / d)^2 * (r - r_sun) / d`` where ``nu`` is the fraction of
    the solar disc seen by the spacecraft (conical umbra and penumbra, with the Earth's limb taken
    on the WGS84 ellipsoid). ``P0`` is 4.56e-6 N/m^2 (1367 W/m^2 divided by c).

    Args:
        area_m2: Cross-section [m^2].
        cr: Radiation pressure coefficient (1 absorbing, 2 reflecting).
        mass_kg: Mass [kg].
        shadow: ``"conical"`` (Earth umbra and penumbra) or ``None`` (always sunlit).
    """

    def __init__(
        self,
        area_m2: float,
        cr: float,
        mass_kg: float,
        shadow: Literal["conical"] | None = "conical",
    ) -> None:
        """Validate and store the parameters."""
        if not (area_m2 > 0 and cr > 0 and mass_kg > 0):
            raise PropagationError("SRP area, coefficient and mass must be positive")
        if shadow not in ("conical", None):
            raise PropagationError(f"unknown shadow model {shadow!r}")
        self.area_m2, self.cr, self.mass_kg = area_m2, cr, mass_kg
        self.shadow = shadow

    def event_functions(self) -> list[Callable[[EnvironmentState, FloatArray], float]]:
        """Return functions that vanish at the umbra and penumbra boundaries.

        The acceleration is continuous there but its derivative is not, which would otherwise
        degrade the accuracy of any step that crosses a boundary.
        """
        if self.shadow != "conical":
            return []

        def angles(env: EnvironmentState, r_gcrf: FloatArray) -> tuple[float, float, float]:
            rot = env.rotation
            return shadow_angles(
                rot @ r_gcrf, rot @ env.sun, EARTH.eq_radius_m, SUN.eq_radius_m, EARTH.flattening
            )

        def umbra_boundary(env: EnvironmentState, r_gcrf: FloatArray) -> float:
            a, b, c = angles(env, r_gcrf)
            return c - (b - a)

        def penumbra_boundary(env: EnvironmentState, r_gcrf: FloatArray) -> float:
            a, b, c = angles(env, r_gcrf)
            return c - (a + b)

        return [umbra_boundary, penumbra_boundary]

    def acceleration(
        self, env: EnvironmentState, r_gcrf: FloatArray, v_gcrf: FloatArray
    ) -> FloatArray:
        """Return the SRP acceleration (zero in the umbra)."""
        sun = env.sun
        to_sat = r_gcrf - sun
        dist = float(np.linalg.norm(to_sat))
        fraction = 1.0
        if self.shadow == "conical":
            rot = env.rotation  # the Earth's limb is an ellipsoid with its axis along ITRF z
            fraction = sunlight_fraction(
                rot @ r_gcrf, rot @ sun, EARTH.eq_radius_m, SUN.eq_radius_m, EARTH.flattening
            )
        if fraction == 0.0:
            return np.zeros(3)
        pressure = SOLAR_PRESSURE_1AU * (ASTRONOMICAL_UNIT_M / dist) ** 2
        out: FloatArray = (
            fraction * pressure * self.cr * self.area_m2 / self.mass_kg * to_sat / dist
        )
        return out


class ThirdBody:
    """Point-mass attraction of the Sun or Moon (analytic ephemerides).

    ``a = GM_b ((s - r) / |s - r|^3 - s / |s|^3)``, the direct term minus the indirect term of the
    Earth's own acceleration. Positions come from the low-precision series of
    :mod:`ratakit.bodies`.

    Args:
        body: ``"sun"`` or ``"moon"``.
    """

    def __init__(self, body: Literal["sun", "moon"]) -> None:
        """Select the attracting body."""
        if body not in ("sun", "moon"):
            raise PropagationError(f"third body must be 'sun' or 'moon', got {body!r}")
        self.body = body
        self._gm = SUN.gm_m3s2 if body == "sun" else MOON.gm_m3s2

    def acceleration(
        self, env: EnvironmentState, r_gcrf: FloatArray, v_gcrf: FloatArray
    ) -> FloatArray:
        """Return the third-body acceleration."""
        s = env.sun if self.body == "sun" else env.moon
        d = s - r_gcrf
        out: FloatArray = self._gm * (d / float(d @ d) ** 1.5 - s / float(s @ s) ** 1.5)
        return out
