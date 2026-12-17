"""Ratakit: Orekit-grade flight dynamics, native to Python. No JVM."""

from ratakit import data
from ratakit.bodies import EARTH, MOON, SUN, Body, moon_position, sun_position
from ratakit.data import DataContext, get_data_context, set_data_context
from ratakit.errors import (
    CcsdsError,
    DataError,
    EventError,
    FrameError,
    OrbitError,
    PropagationError,
    RatakitError,
    RatakitWarning,
    Sgp4Error,
    TimeError,
    TleError,
)
from ratakit.frames import Frame, LocalFrame, transform_states
from ratakit.geodesy import Geodetic
from ratakit.io import Tle, parse_tle_file
from ratakit.orbits import AnomalyType, Circular, Equinoctial, Keplerian, State, StateArray
from ratakit.propagation import (
    Drag,
    ForceModel,
    HarmonicGravity,
    KeplerPropagator,
    NumericalPropagator,
    PointMassGravity,
    PropagationResult,
    Propagator,
    Sgp4Propagator,
    SolarRadiationPressure,
    ThirdBody,
    propagate_tles,
)
from ratakit.time import Duration, Epoch, EpochArray, TimeScale

__version__ = "0.0.3"

__all__ = [
    "EARTH",
    "MOON",
    "SUN",
    "AnomalyType",
    "Body",
    "CcsdsError",
    "Circular",
    "DataContext",
    "DataError",
    "Drag",
    "Duration",
    "ForceModel",
    "HarmonicGravity",
    "NumericalPropagator",
    "PointMassGravity",
    "PropagationResult",
    "SolarRadiationPressure",
    "ThirdBody",
    "Epoch",
    "EpochArray",
    "Equinoctial",
    "EventError",
    "Frame",
    "FrameError",
    "Geodetic",
    "KeplerPropagator",
    "Keplerian",
    "LocalFrame",
    "OrbitError",
    "PropagationError",
    "Propagator",
    "RatakitError",
    "RatakitWarning",
    "Sgp4Error",
    "Sgp4Propagator",
    "State",
    "StateArray",
    "TimeError",
    "TimeScale",
    "Tle",
    "TleError",
    "__version__",
    "data",
    "get_data_context",
    "moon_position",
    "parse_tle_file",
    "propagate_tles",
    "set_data_context",
    "sun_position",
    "transform_states",
]
