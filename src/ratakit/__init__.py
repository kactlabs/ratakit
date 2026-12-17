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
from ratakit.orbits import AnomalyType, Circular, Equinoctial, Keplerian, State, StateArray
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
    "Duration",
    "Epoch",
    "EpochArray",
    "Equinoctial",
    "EventError",
    "Frame",
    "FrameError",
    "Geodetic",
    "Keplerian",
    "LocalFrame",
    "OrbitError",
    "PropagationError",
    "RatakitError",
    "RatakitWarning",
    "Sgp4Error",
    "State",
    "StateArray",
    "TimeError",
    "TimeScale",
    "TleError",
    "__version__",
    "data",
    "get_data_context",
    "moon_position",
    "set_data_context",
    "sun_position",
    "transform_states",
]
