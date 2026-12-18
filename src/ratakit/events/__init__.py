"""Event detection: ground stations, passes, eclipses, nodes and apsides."""

from ratakit.events.detectors import (
    ApsideDetector,
    EclipseDetector,
    ElevationDetector,
    EventDetector,
    FunctionDetector,
    NodeDetector,
)
from ratakit.events.search import Event, Pass, find_events, find_passes, passes_to_array
from ratakit.events.station import ElevationMask, GroundStation, LookAngles

__all__ = [
    "ApsideDetector",
    "EclipseDetector",
    "ElevationDetector",
    "ElevationMask",
    "Event",
    "EventDetector",
    "FunctionDetector",
    "GroundStation",
    "LookAngles",
    "NodeDetector",
    "Pass",
    "find_events",
    "find_passes",
    "passes_to_array",
]
