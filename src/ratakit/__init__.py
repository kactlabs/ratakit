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

__version__ = "0.0.2.dev0"

__all__ = [
    "CcsdsError",
    "DataError",
    "EventError",
    "FrameError",
    "PropagationError",
    "RatakitError",
    "RatakitWarning",
    "Sgp4Error",
    "TimeError",
    "TleError",
    "__version__",
]
