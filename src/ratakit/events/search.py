"""Event search and pass prediction.

The search samples every detector's g function at ``max_check_s`` intervals in one vectorized
call, brackets each sign change, and refines it with Brent's method (:func:`scipy.optimize.brentq`)
to ``threshold_s``. A pair of crossings closer together than ``max_check_s`` (for example a pass
shorter than the sampling step) is still found when g has a single extremum between them: the
search locates the extremum near every sample where g comes closest to zero. Crossings that are
closer together than ``max_check_s`` and separated by several extrema can be missed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize_scalar

from ratakit.data import DataContext
from ratakit.errors import EventError
from ratakit.events.detectors import ElevationDetector, EventDetector
from ratakit.events.station import GroundStation
from ratakit.frames import Frame
from ratakit.orbits import State, StateArray
from ratakit.propagation.base import Propagator
from ratakit.propagation.numerical import NumericalPropagator
from ratakit.time import Epoch, EpochArray

__all__ = ["Event", "Pass", "find_events", "find_passes", "passes_to_array"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Event:
    """A detected event.

    Attributes:
        epoch: Time of the zero crossing.
        detector: The detector that found it.
        increasing: True if g crossed zero upward.
        label: Description, for example ``"AOS"`` or ``"umbra entry"``.
        state: Satellite state at the event, in GCRF.
    """

    epoch: Epoch
    detector: EventDetector
    increasing: bool
    label: str
    state: State


@dataclass(frozen=True)
class Pass:
    """A complete pass over a ground station.

    Attributes:
        aos: Acquisition of signal (rising through the elevation mask).
        los: Loss of signal (setting through the mask).
        tca: Time of maximum elevation (closest approach in elevation).
        max_elevation_rad: Maximum elevation [rad].
    """

    aos: Epoch
    los: Epoch
    tca: Epoch
    max_elevation_rad: float

    @property
    def max_elevation_deg(self) -> float:
        """Maximum elevation [deg]."""
        return float(np.degrees(self.max_elevation_rad))

    @property
    def duration_s(self) -> float:
        """Time from AOS to LOS [s]."""
        return (self.los - self.aos).total_seconds()


def _validate(start: Epoch, end: Epoch, max_check_s: float, threshold_s: float) -> None:
    if not end > start:
        raise EventError("the search end must be after its start")
    if not (max_check_s > 0.0 and threshold_s > 0.0):
        raise EventError("max_check_s and threshold_s must be positive")


def _source(propagator: Propagator, start: Epoch, end: Epoch) -> Propagator:
    """Return a propagator that is cheap to evaluate at single epochs over ``[start, end]``."""
    if isinstance(propagator, NumericalPropagator):
        return propagator.ephemeris(start, end)
    return propagator


def _states(propagator: Propagator, start: Epoch, offsets: FloatArray) -> StateArray:
    epochs = EpochArray(np.full(offsets.shape, start.days, dtype=np.int64), start.seconds + offsets)
    out = propagator.propagate(epochs, Frame.GCRF)
    assert isinstance(out, StateArray)
    return out


def _brackets(
    g_at: Callable[[float], float],
    offsets: FloatArray,
    values: FloatArray,
    threshold_s: float,
) -> list[tuple[float, float, bool]]:
    """Return ``(t_lo, t_hi, increasing)`` intervals that each contain one zero crossing.

    Sign changes between consecutive samples give a bracket directly. A pair of crossings that
    falls between samples (g dips across zero and back within one interval, as in a pass shorter
    than the sampling step) is found at samples where g comes closest to zero without changing
    sign: the extremum is located by bounded Brent minimization, and if it lies across zero the
    interval is split there.
    """
    positive = values >= 0.0
    out: list[tuple[float, float, bool]] = []
    for i in np.nonzero(positive[1:] != positive[:-1])[0]:
        out.append((float(offsets[i]), float(offsets[i + 1]), bool(positive[i + 1])))
    inner = np.arange(1, values.size - 1)
    same = (positive[inner - 1] == positive[inner]) & (positive[inner] == positive[inner + 1])
    toward_zero = np.where(
        positive[inner],
        (values[inner] <= values[inner - 1]) & (values[inner] <= values[inner + 1]),
        (values[inner] >= values[inner - 1]) & (values[inner] >= values[inner + 1]),
    )
    for i in inner[same & toward_zero]:
        sign = 1.0 if positive[i] else -1.0  # minimize g above zero, maximize it below
        lo, hi = float(offsets[i - 1]), float(offsets[i + 1])
        best = minimize_scalar(
            lambda t, s=sign: s * g_at(t), bounds=(lo, hi), method="bounded",
            options={"xatol": threshold_s},
        )  # fmt: skip
        if float(best.fun) < 0.0:  # sign * g < 0: the extremum lies on the other side of zero
            t_ext = float(best.x)
            out.append((lo, t_ext, not positive[i]))
            out.append((t_ext, hi, bool(positive[i])))
    return out


def find_events(
    propagator: Propagator,
    detectors: EventDetector | Sequence[EventDetector],
    start: Epoch,
    end: Epoch,
    max_check_s: float = 60.0,
    threshold_s: float = 1e-3,
) -> list[Event]:
    """Find the zero crossings of one or more detectors between two epochs.

    Args:
        propagator: Any propagator (SGP4, Keplerian, numerical). A numerical propagator is
            integrated once over the span and evaluated from its dense output.
        detectors: One detector or a sequence of detectors.
        start: Start of the search.
        end: End of the search.
        max_check_s: Sampling interval of the coarse search [s].
        threshold_s: Time accuracy of each event [s] (Brent's method tolerance).

    Returns:
        Events of all detectors, sorted by time.

    Raises:
        EventError: For an empty or reversed interval or non-positive step settings.
    """
    _validate(start, end, max_check_s, threshold_s)
    group = [detectors] if not isinstance(detectors, Sequence) else list(detectors)
    source = _source(propagator, start, end)
    span = (end - start).total_seconds()
    offsets = np.arange(0.0, span, max_check_s)
    offsets = np.append(offsets, span)
    samples = _states(source, start, offsets)

    events: list[tuple[float, Event]] = []
    for detector in group:
        values = detector.g(samples)

        def g_at(t: float, d: EventDetector = detector) -> float:
            return float(d.g(_states(source, start, np.array([t])))[0])

        brackets = _brackets(g_at, offsets, values, threshold_s)
        for t_lo, t_hi, increasing in brackets:
            if detector.direction and (detector.direction > 0) != increasing:
                continue
            t_root = float(brentq(g_at, t_lo, t_hi, xtol=threshold_s))
            state = _states(source, start, np.array([t_root]))[0]
            assert isinstance(state, State)
            epoch = start + t_root
            events.append(
                (t_root, Event(epoch, detector, increasing, detector.label(increasing), state))
            )
    events.sort(key=lambda item: item[0])
    return [event for _, event in events]


def find_passes(
    propagator: Propagator,
    station: GroundStation,
    start: Epoch,
    end: Epoch,
    max_check_s: float = 60.0,
    threshold_s: float = 1e-3,
    ctx: DataContext | None = None,
) -> list[Pass]:
    """Predict the complete passes of a satellite over a ground station.

    A pass starts when the elevation rises through the station's mask and ends when it sets.
    Passes already in progress at ``start`` or still in progress at ``end`` are not returned.
    The time of maximum elevation is found by bounded Brent minimization of ``-elevation``.

    Args:
        propagator: Any propagator.
        station: The ground station (its mask defines visibility).
        start: Start of the search.
        end: End of the search.
        max_check_s: Sampling interval of the coarse search [s].
        threshold_s: Time accuracy of AOS, LOS and TCA [s].
        ctx: Data context for the Earth-fixed frame (default: the active context).

    Returns:
        Passes in time order. :func:`passes_to_array` converts them to a structured array.
    """
    _validate(start, end, max_check_s, threshold_s)
    source = _source(propagator, start, end)
    detector = ElevationDetector(station, ctx=ctx)
    events = find_events(source, detector, start, end, max_check_s, threshold_s)
    passes: list[Pass] = []
    for rise, fall in zip(events, events[1:], strict=False):
        if not (rise.increasing and not fall.increasing):
            continue
        t_rise = (rise.epoch - start).total_seconds()
        t_fall = (fall.epoch - start).total_seconds()

        def minus_elevation(t: float) -> float:
            states = _states(source, start, np.array([t]))
            return -float(station.look_angles(states, ctx).elevation_rad[0])

        best = minimize_scalar(
            minus_elevation,
            bounds=(t_rise, t_fall),
            method="bounded",
            options={"xatol": threshold_s},
        )
        passes.append(Pass(rise.epoch, fall.epoch, start + float(best.x), -float(best.fun)))
    return passes


_PASS_DTYPE = np.dtype(
    [
        ("aos", "datetime64[ns]"),
        ("los", "datetime64[ns]"),
        ("tca", "datetime64[ns]"),
        ("max_elevation_deg", "f8"),
        ("duration_s", "f8"),
    ]
)


def _utc_datetime64(epoch: Epoch) -> np.datetime64:
    text = epoch.to_iso(digits=9)
    if ":60." in text:
        raise EventError(f"{text} lies inside a leap second, which datetime64 cannot represent")
    return np.datetime64(text[:-1], "ns")


def passes_to_array(passes: Sequence[Pass]) -> NDArray[np.void]:
    """Return passes as a structured NumPy array (UTC times as ``datetime64[ns]``).

    Fields: ``aos``, ``los``, ``tca``, ``max_elevation_deg``, ``duration_s``.

    Raises:
        EventError: If a time falls inside a leap second (not representable as datetime64).
    """
    out = np.empty(len(passes), dtype=_PASS_DTYPE)
    for i, p in enumerate(passes):
        out[i] = (
            _utc_datetime64(p.aos),
            _utc_datetime64(p.los),
            _utc_datetime64(p.tca),
            p.max_elevation_deg,
            p.duration_s,
        )
    return out
