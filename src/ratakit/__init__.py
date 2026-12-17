"""Ratakit: Orekit-grade flight dynamics, native to Python. No JVM."""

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
from ratakit.time import Duration, Epoch, EpochArray, TimeScale

__version__ = "0.0.2.dev0"

__all__ = [
    "CcsdsError",
    "DataError",
    "Duration",
    "Epoch",
    "EpochArray",
    "EventError",
    "FrameError",
    "PropagationError",
    "RatakitError",
    "RatakitWarning",
    "Sgp4Error",
    "TimeError",
    "TimeScale",
    "TleError",
    "__version__",
]
