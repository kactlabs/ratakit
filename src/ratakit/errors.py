"""Exception hierarchy and warning category for Ratakit."""


class RatakitError(Exception):
    """Base class for all Ratakit errors."""


class TimeError(RatakitError):
    """Invalid epoch, time scale or leap-second conversion."""


class DataError(RatakitError):
    """Missing, malformed or unreadable bundled or user data."""


class FrameError(RatakitError):
    """Invalid or unsupported reference-frame conversion."""


class TleError(RatakitError):
    """Malformed two-line element set."""


class Sgp4Error(RatakitError):
    """SGP4/SDP4 propagation failure, carrying the SGP4 error code."""

    def __init__(self, message: str, code: int | None = None) -> None:
        """Create the error with a message and an optional SGP4 error code."""
        super().__init__(message)
        self.code = code


class OrbitError(RatakitError):
    """Invalid orbit elements, state or body definition."""


class PropagationError(RatakitError):
    """Orbit propagation failure."""


class EventError(RatakitError):
    """Event detection failure."""


class CcsdsError(RatakitError):
    """Invalid CCSDS file content."""


class RatakitWarning(UserWarning):
    """Warning for stale EOP data or extrapolation."""
