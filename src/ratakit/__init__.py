"""Ratakit: Orekit-grade flight dynamics, native to Python. No JVM."""

from ratakit import data
from ratakit.data import DataContext, get_data_context, set_data_context
from ratakit.errors import (
    CcsdsError,
    DataError,
    EventError,
    FrameError,
    PropagationError,
    RatakitError,
    RatakitWarning,
    Sgp4Error,
    TimeError,
    TleError,
)
from ratakit.frames import Frame, LocalFrame, transform_states
from ratakit.geodesy import Geodetic
from ratakit.time import Duration, Epoch, EpochArray, TimeScale

__version__ = "0.0.3"

__all__ = [
    "CcsdsError",
    "DataContext",
    "DataError",
    "Duration",
    "Epoch",
    "EpochArray",
    "EventError",
    "Frame",
    "FrameError",
    "Geodetic",
    "LocalFrame",
    "PropagationError",
    "RatakitError",
    "RatakitWarning",
    "Sgp4Error",
    "TimeError",
    "TimeScale",
    "TleError",
    "data",
    "transform_states",
    "get_data_context",
    "set_data_context",
    "__version__",
]
