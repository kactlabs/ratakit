"""Epochs, durations and time scales.

An :class:`Epoch` is an instant stored on the TAI scale as ``(days, seconds)``: whole days
since J2000 (2000-01-01T12:00:00 TAI) plus seconds of that day. Splitting keeps
sub-nanosecond resolution over centuries, which a single float64 cannot.
"""

from __future__ import annotations

import enum
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit._impl import timescales as ts
from ratakit.data import get_data_context
from ratakit.errors import TimeError

__all__ = ["Duration", "Epoch", "EpochArray", "TimeScale"]

_SECONDS_PER_DAY = 86400
_NS_PER_DAY = _SECONDS_PER_DAY * 10**9
_JD_AT_CIVIL_J2000 = 2451544.5  # JD of 2000-01-01T00:00 (label form origin)


class TimeScale(enum.Enum):
    """Supported time scales."""

    UTC = "UTC"
    TAI = "TAI"
    TT = "TT"
    TDB = "TDB"
    GPS = "GPS"


def _to_tai(
    label_day: ArrayLike,
    label_sec: ArrayLike,
    scale: TimeScale,
    allow_extrapolation: bool,
) -> tuple[ts.IntArray, ts.FloatArray]:
    """Convert a calendar label in ``scale`` to TAI (J2000 form)."""
    if scale is TimeScale.UTC:
        return ts.utc_to_tai(
            label_day, label_sec, get_data_context().leap_seconds, allow_extrapolation
        )
    sec = np.asarray(label_sec, dtype=np.float64)
    if np.any(~np.isfinite(sec) | (sec < 0) | (sec >= _SECONDS_PER_DAY)):
        raise TimeError(f"seconds of day must be in [0, 86400) for scale {scale.value}")
    days, secs = ts.normalize(label_day, sec - ts.HALF_DAY_S)
    if scale is TimeScale.TAI:
        return days, secs
    if scale is TimeScale.TT:
        return ts.tai_from_tt(days, secs)
    if scale is TimeScale.GPS:
        return ts.tai_from_gps(days, secs)
    tt_days, tt_secs = ts.tt_from_tdb(days, secs)
    return ts.tai_from_tt(tt_days, tt_secs)


def _from_tai(
    days: ArrayLike,
    secs: ArrayLike,
    scale: TimeScale,
    allow_extrapolation: bool,
) -> tuple[ts.IntArray, ts.FloatArray]:
    """Convert TAI (J2000 form) to the calendar label ``(civil_day, sec_of_day)`` in ``scale``."""
    if scale is TimeScale.UTC:
        return ts.tai_to_utc(days, secs, get_data_context().leap_seconds, allow_extrapolation)
    if scale is TimeScale.TAI:
        d, s = ts.normalize(days, secs)
    elif scale is TimeScale.GPS:
        d, s = ts.gps_from_tai(days, secs)
    else:
        d, s = ts.tt_from_tai(days, secs)
        if scale is TimeScale.TDB:
            d, s = ts.tdb_from_tt(d, s)
    return ts.normalize(d, s + ts.HALF_DAY_S)


@dataclass(frozen=True, order=True)
class Duration:
    """A signed time span stored as whole days plus seconds in ``[0, 86400)``.

    The split form keeps nanosecond accuracy for spans of a century, where a float64
    number of seconds would only resolve about 0.5 microseconds.
    """

    days: int
    seconds: float

    def __post_init__(self) -> None:
        """Normalize so that ``0 <= seconds < 86400``."""
        if not math.isfinite(self.seconds):
            raise TimeError("duration seconds must be finite")
        d, s = ts.normalize(self.days, self.seconds)
        object.__setattr__(self, "days", int(d))
        object.__setattr__(self, "seconds", float(s))

    @classmethod
    def from_seconds(cls, seconds: float) -> Duration:
        """Create a Duration from a float number of seconds."""
        return cls(0, float(seconds))

    def total_seconds(self) -> float:
        """Return the span as float seconds (resolution limited by float64 for long spans)."""
        return self.days * float(_SECONDS_PER_DAY) + self.seconds

    def __neg__(self) -> Duration:
        """Return the negated duration."""
        return Duration(-self.days, -self.seconds)

    def __add__(self, other: object) -> Duration:
        """Add another Duration or a number of seconds."""
        if isinstance(other, Duration):
            return Duration(self.days + other.days, self.seconds + other.seconds)
        if isinstance(other, int | float):
            return Duration(self.days, self.seconds + float(other))
        return NotImplemented

    def __sub__(self, other: object) -> Duration:
        """Subtract another Duration or a number of seconds."""
        if isinstance(other, Duration):
            return Duration(self.days - other.days, self.seconds - other.seconds)
        if isinstance(other, int | float):
            return Duration(self.days, self.seconds - float(other))
        return NotImplemented


_ISO_RE = re.compile(
    r"^\s*(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2})(?::(\d{2})(?::(\d{2})(\.\d+)?)?)?)?"
    r"\s*(Z)?\s*$"
)


@dataclass(frozen=True, order=True)
class Epoch:
    """An instant in time, stored as TAI ``(days since J2000, seconds of day)``."""

    days: int
    seconds: float

    def __post_init__(self) -> None:
        """Normalize so that ``0 <= seconds < 86400``."""
        if not math.isfinite(self.seconds):
            raise TimeError("epoch seconds must be finite")
        d, s = ts.normalize(self.days, self.seconds)
        object.__setattr__(self, "days", int(d))
        object.__setattr__(self, "seconds", float(s))

    # ---- constructors ------------------------------------------------------------
    @classmethod
    def from_calendar(
        cls,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: float = 0.0,
        scale: TimeScale = TimeScale.UTC,
        *,
        allow_extrapolation: bool = False,
    ) -> Epoch:
        """Create an Epoch from calendar fields in ``scale``.

        ``second`` may be 60 (up to but excluding 61) only at 23:59 on a UTC leap-second day.

        Raises:
            TimeError: For invalid fields, UTC before 1972, or UTC past the leap-second
                table expiry unless ``allow_extrapolation`` is true.
        """
        if not 1 <= month <= 12:
            raise TimeError(f"month must be 1-12, got {month}")
        civil = int(ts.days_from_civil(year, month, day))
        if tuple(int(v) for v in ts.civil_from_days(civil)) != (year, month, day):
            raise TimeError(f"invalid calendar date {year:04d}-{month:02d}-{day:02d}")
        if not (0 <= hour < 24 and 0 <= minute < 60 and 0.0 <= second < 61.0):
            raise TimeError(f"invalid time of day {hour:02d}:{minute:02d}:{second}")
        if second >= 60.0 and not (hour == 23 and minute == 59):
            raise TimeError("second 60 is only valid at 23:59 on a leap-second day")
        sod = hour * 3600 + minute * 60 + float(second)
        d, s = _to_tai(civil, sod, scale, allow_extrapolation)
        return cls(int(d), float(s))

    @classmethod
    def from_iso(
        cls,
        text: str,
        scale: TimeScale = TimeScale.UTC,
        *,
        allow_extrapolation: bool = False,
    ) -> Epoch:
        """Parse an ISO 8601 date-time such as ``2016-12-31T23:59:60.5``.

        Accepts ``YYYY-MM-DD`` optionally followed by ``Thh``, ``Thh:mm`` or
        ``Thh:mm:ss[.fff]``. A trailing ``Z`` is allowed for UTC only. Other UTC offsets
        are rejected; convert to UTC first.

        Raises:
            TimeError: If the text is not understood or the instant is invalid.
        """
        m = _ISO_RE.match(text)
        if m is None:
            raise TimeError(f"unsupported ISO 8601 string: {text!r}")
        if m.group(8) and scale is not TimeScale.UTC:
            raise TimeError("a 'Z' suffix means UTC but a different scale was requested")
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hour = int(m.group(4) or 0)
        minute = int(m.group(5) or 0)
        second = float((m.group(6) or "0") + (m.group(7) or ""))
        return cls.from_calendar(
            year, month, day, hour, minute, second, scale, allow_extrapolation=allow_extrapolation
        )

    @classmethod
    def from_datetime(
        cls, dt: datetime, scale: TimeScale = TimeScale.UTC, *, allow_extrapolation: bool = False
    ) -> Epoch:
        """Create an Epoch from a ``datetime``.

        Timezone-aware values are converted to UTC first. Naive values are taken to be
        in ``scale`` (UTC by default).
        """
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
            scale = TimeScale.UTC
        return cls.from_calendar(
            dt.year,
            dt.month,
            dt.day,
            dt.hour,
            dt.minute,
            dt.second + dt.microsecond / 1e6,
            scale,
            allow_extrapolation=allow_extrapolation,
        )

    @classmethod
    def from_datetime64(
        cls,
        value: np.datetime64,
        scale: TimeScale = TimeScale.UTC,
        *,
        allow_extrapolation: bool = False,
    ) -> Epoch:
        """Create an Epoch from a scalar ``numpy.datetime64`` (taken to be in ``scale``).

        Use :meth:`EpochArray.from_datetime64` for arrays.
        """
        arr = np.asarray(value)
        if arr.dtype.kind != "M":
            raise TimeError("expected a numpy.datetime64 value")
        if arr.ndim != 0:
            raise TimeError("use EpochArray.from_datetime64 for arrays")
        civil, sod = _datetime64_label(arr)
        d, s = _to_tai(civil, sod, scale, allow_extrapolation)
        return cls(int(d), float(s))

    @classmethod
    def now(cls) -> Epoch:
        """Return the current system time as an Epoch (resolution is that of the OS clock)."""
        return cls.from_datetime(datetime.now(timezone.utc))

    @classmethod
    def range(
        cls,
        start: Epoch,
        end: Epoch | None = None,
        *,
        duration_s: float | None = None,
        step_s: float,
    ) -> EpochArray:
        """Return evenly spaced epochs from ``start``, including ``end`` when it falls on a step.

        Give exactly one of ``end`` or ``duration_s``. Steps are generated as
        ``start + k * step_s``.

        Raises:
            TimeError: If the arguments are inconsistent or ``step_s <= 0``.
        """
        if (end is None) == (duration_s is None):
            raise TimeError("give exactly one of end or duration_s")
        if not step_s > 0:
            raise TimeError("step_s must be positive")
        span = (end - start).total_seconds() if end is not None else float(duration_s or 0.0)
        if span < 0:
            raise TimeError("end must not precede start")
        n = int(math.floor(span / step_s + 1e-9)) + 1
        total = np.arange(n, dtype=np.float64) * step_s
        whole = np.floor(total / _SECONDS_PER_DAY)
        return EpochArray(
            start.days + whole.astype(np.int64),
            start.seconds + (total - whole * _SECONDS_PER_DAY),
        )

    # ---- conversion --------------------------------------------------------------
    def _label(self, scale: TimeScale, allow_extrapolation: bool) -> tuple[int, float]:
        d, s = _from_tai(self.days, self.seconds, scale, allow_extrapolation)
        return int(d), float(s)

    def to_iso(
        self,
        scale: TimeScale = TimeScale.UTC,
        *,
        digits: int = 9,
        allow_extrapolation: bool = False,
    ) -> str:
        """Format as ``YYYY-MM-DDThh:mm:ss.fffffffff`` in ``scale`` (``Z`` appended for UTC).

        Inside a UTC leap second the seconds field reads 60.

        Args:
            scale: Time scale of the printed calendar fields.
            digits: Fractional-second digits, 0 to 9. Output is rounded to this many digits.
            allow_extrapolation: Permit UTC past the leap-second table expiry.

        Raises:
            TimeError: For invalid ``digits`` or a year outside 1-9999.
        """
        if not 0 <= digits <= 9:
            raise TimeError("digits must be between 0 and 9")
        unit = 10**digits
        if scale is TimeScale.UTC:
            # TAI-UTC is whole seconds, so rounding the TAI fraction rounds the UTC fraction.
            d, s = ts.normalize(self.days, round(self.seconds, digits))
            utc_day, utc_sec = ts.tai_to_utc(
                d, s, get_data_context().leap_seconds, allow_extrapolation
            )
            civil, sod = int(utc_day), float(utc_sec)
        else:
            civil, sod = self._label(scale, allow_extrapolation)
            d2, s2 = ts.normalize(civil, round(sod, digits))
            civil, sod = int(d2), float(s2)
        scaled = round(sod * unit)
        whole, frac = divmod(scaled, unit)
        if whole >= _SECONDS_PER_DAY:
            hh, mm, ss = 23, 59, 60 + (whole - _SECONDS_PER_DAY)
        else:
            hh, mm, ss = whole // 3600, (whole % 3600) // 60, whole % 60
        year, month, day = (int(v) for v in ts.civil_from_days(civil))
        if not 1 <= year <= 9999:
            raise TimeError(f"year {year} cannot be formatted")
        text = f"{year:04d}-{month:02d}-{day:02d}T{hh:02d}:{mm:02d}:{ss:02d}"
        if digits:
            text += f".{frac:0{digits}d}"
        return text + ("Z" if scale is TimeScale.UTC else "")

    def jd(self, scale: TimeScale = TimeScale.TT, *, allow_extrapolation: bool = False) -> float:
        """Return the Julian Date in ``scale`` as a float (about 1e-5 s resolution).

        For UTC, the fractional day on a leap-second day is measured on an 86400 s day, so the
        leap second itself maps slightly past midnight.
        """
        d, s = self._label(scale, allow_extrapolation)
        return _JD_AT_CIVIL_J2000 + d + s / _SECONDS_PER_DAY

    def mjd(self, scale: TimeScale = TimeScale.TT, *, allow_extrapolation: bool = False) -> float:
        """Return the Modified Julian Date (JD - 2400000.5) in ``scale``."""
        return self.jd(scale, allow_extrapolation=allow_extrapolation) - 2400000.5

    # ---- arithmetic --------------------------------------------------------------
    @overload
    def __sub__(self, other: Epoch) -> Duration: ...
    @overload
    def __sub__(self, other: Duration | float) -> Epoch: ...
    def __sub__(self, other: object) -> Duration | Epoch:
        """Return the Duration between two Epochs, or an earlier Epoch."""
        if isinstance(other, Epoch):
            return Duration(self.days - other.days, self.seconds - other.seconds)
        if isinstance(other, Duration):
            return Epoch(self.days - other.days, self.seconds - other.seconds)
        if isinstance(other, int | float):
            return Epoch(self.days, self.seconds - float(other))
        return NotImplemented

    def __add__(self, other: object) -> Epoch:
        """Return a later Epoch by a Duration or a number of seconds."""
        if isinstance(other, Duration):
            return Epoch(self.days + other.days, self.seconds + other.seconds)
        if isinstance(other, int | float):
            return Epoch(self.days, self.seconds + float(other))
        return NotImplemented


def _datetime64_label(values: NDArray[np.datetime64]) -> tuple[ts.IntArray, ts.FloatArray]:
    """Split datetime64 values into ``(civil_day, sec_of_day)`` labels."""
    if np.any(np.isnat(values)):
        raise TimeError("NaT is not a valid epoch")
    ns = values.astype("datetime64[ns]").astype(np.int64)
    unix_day = np.floor_divide(ns, _NS_PER_DAY)
    rem = ns - unix_day * _NS_PER_DAY
    civil = unix_day - 10957
    return civil.astype(np.int64), rem / 1e9


@dataclass(frozen=True, eq=False)
class EpochArray:
    """A 1-D vector of epochs stored as TAI ``days`` (int64) and ``seconds`` (float64)."""

    days: NDArray[np.int64]
    seconds: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate shapes and normalize seconds into ``[0, 86400)``."""
        d = np.asarray(self.days, dtype=np.int64)
        s = np.asarray(self.seconds, dtype=np.float64)
        if d.ndim != 1 or d.shape != s.shape:
            raise TimeError("days and seconds must be 1-D arrays of equal length")
        if not np.all(np.isfinite(s)):
            raise TimeError("epoch seconds must be finite")
        d, s = ts.normalize(d, s)
        d.flags.writeable = False
        s.flags.writeable = False
        object.__setattr__(self, "days", d)
        object.__setattr__(self, "seconds", s)

    @classmethod
    def from_epochs(cls, epochs: Sequence[Epoch]) -> EpochArray:
        """Create an EpochArray from a sequence of Epochs."""
        return cls(
            np.array([e.days for e in epochs], dtype=np.int64),
            np.array([e.seconds for e in epochs], dtype=np.float64),
        )

    @classmethod
    def from_datetime64(
        cls,
        values: ArrayLike,
        scale: TimeScale = TimeScale.UTC,
        *,
        allow_extrapolation: bool = False,
    ) -> EpochArray:
        """Create an EpochArray from a 1-D ``numpy.datetime64`` array (taken to be in ``scale``)."""
        arr = np.asarray(values)
        if arr.dtype.kind != "M" or arr.ndim != 1:
            raise TimeError("expected a 1-D numpy.datetime64 array")
        civil, sod = _datetime64_label(arr)
        d, s = _to_tai(civil, sod, scale, allow_extrapolation)
        return cls(d, s)

    def __len__(self) -> int:
        """Return the number of epochs."""
        return int(self.days.shape[0])

    @overload
    def __getitem__(self, index: int) -> Epoch: ...
    @overload
    def __getitem__(self, index: slice | NDArray[np.bool_] | NDArray[np.int_]) -> EpochArray: ...
    def __getitem__(
        self, index: int | np.integer[Any] | slice | NDArray[np.bool_] | NDArray[np.int_]
    ) -> Epoch | EpochArray:
        """Return one Epoch for an integer index, or an EpochArray for slices and masks."""
        if isinstance(index, int | np.integer):
            return Epoch(int(self.days[index]), float(self.seconds[index]))
        return EpochArray(self.days[index], self.seconds[index])

    def __iter__(self) -> Iterator[Epoch]:
        """Iterate over the epochs."""
        for i in range(len(self)):
            yield self[i]

    def jd(
        self, scale: TimeScale = TimeScale.TT, *, allow_extrapolation: bool = False
    ) -> NDArray[np.float64]:
        """Return Julian Dates in ``scale`` (see :meth:`Epoch.jd`)."""
        d, s = _from_tai(self.days, self.seconds, scale, allow_extrapolation)
        out: NDArray[np.float64] = _JD_AT_CIVIL_J2000 + d + s / _SECONDS_PER_DAY
        return out

    def seconds_since(self, epoch: Epoch) -> NDArray[np.float64]:
        """Return float seconds elapsed since ``epoch`` for each element."""
        out: NDArray[np.float64] = (self.days - epoch.days) * float(_SECONDS_PER_DAY) + (
            self.seconds - epoch.seconds
        )
        return out
