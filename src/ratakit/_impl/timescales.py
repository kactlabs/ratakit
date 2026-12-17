"""Private time-scale kernels: calendar math, leap seconds, TT/GPS shifts and TDB-TT.

All functions take array-likes and return NumPy arrays (possibly 0-d). Instants are
carried as a split pair ``(days, seconds)`` to keep sub-nanosecond resolution:

* TAI-based "J2000 form": ``days`` counts days since 2000-01-01T12:00:00 (TAI) and
  ``seconds`` is the offset within that day, in ``[0, 86400)``.
* "Label form": ``(civil_day, seconds_of_day)`` where ``civil_day`` counts days since
  2000-01-01T00:00:00 of the scale's own calendar. On a UTC leap-second day
  ``seconds_of_day`` may reach 86401.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit.errors import TimeError

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

SECONDS_PER_DAY = 86400
HALF_DAY_S = 43200
TT_MINUS_TAI_S = 32.184
TAI_MINUS_GPS_S = 19
_UNIX_TO_J2000_CIVIL_DAYS = 10957  # days from 1970-01-01 to 2000-01-01


def _i64(x: ArrayLike) -> IntArray:
    return np.asarray(x, dtype=np.int64)


def _f64(x: ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=np.float64)


# --------------------------------------------------------------------------------------
# Calendar
# --------------------------------------------------------------------------------------
def days_from_civil(year: ArrayLike, month: ArrayLike, day: ArrayLike) -> IntArray:
    """Return days since 2000-01-01 for proleptic Gregorian dates.

    Integer algorithm from H. Hinnant, "chrono-Compatible Low-Level Date Algorithms".

    Args:
        year: Calendar year.
        month: Month, 1-12.
        day: Day of month, 1-31.

    Returns:
        Civil day number counted from 2000-01-01 (day 0).
    """
    y = _i64(year)
    m = _i64(month)
    d = _i64(day)
    y = y - (m <= 2)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    mp = (m + 9) % 12
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    unix_days: IntArray = era * 146097 + doe - 719468
    return unix_days - _UNIX_TO_J2000_CIVIL_DAYS


def civil_from_days(civil_day: ArrayLike) -> tuple[IntArray, IntArray, IntArray]:
    """Return ``(year, month, day)`` for days since 2000-01-01.

    Inverse of :func:`days_from_civil` (Hinnant).
    """
    z = _i64(civil_day) + _UNIX_TO_J2000_CIVIL_DAYS + 719468
    era = np.floor_divide(z, 146097)
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = np.where(mp < 10, mp + 3, mp - 9)
    y = y + (m <= 2)
    return y.astype(np.int64), m.astype(np.int64), d.astype(np.int64)


def normalize(days: ArrayLike, seconds: ArrayLike) -> tuple[IntArray, FloatArray]:
    """Carry whole days out of ``seconds`` so that ``0 <= seconds < 86400``."""
    d = _i64(days)
    s = _f64(seconds)
    carry = np.floor(s / SECONDS_PER_DAY).astype(np.int64)
    s = s - carry * float(SECONDS_PER_DAY)
    over = s >= SECONDS_PER_DAY
    under = s < 0.0
    carry = carry + over.astype(np.int64) - under.astype(np.int64)
    s = np.where(over, s - SECONDS_PER_DAY, np.where(under, s + SECONDS_PER_DAY, s))
    return d + carry, s


# --------------------------------------------------------------------------------------
# Leap seconds (UTC <-> TAI)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class LeapSecondTable:
    """TAI-UTC step table.

    Attributes:
        start_days: Civil day (days since 2000-01-01) on which each offset takes effect,
            strictly increasing.
        offsets_s: TAI-UTC in whole seconds from that day on.
        expires_day: First civil day for which the table is no longer authoritative.
    """

    start_days: IntArray
    offsets_s: IntArray
    expires_day: int

    def __post_init__(self) -> None:
        """Validate the table."""
        if self.start_days.ndim != 1 or self.start_days.shape != self.offsets_s.shape:
            raise TimeError("leap-second table needs matching 1-D start_days and offsets_s")
        if self.start_days.size == 0:
            raise TimeError("leap-second table is empty")
        if np.any(np.diff(self.start_days) <= 0):
            raise TimeError("leap-second table dates must be strictly increasing")
        if self.expires_day <= int(self.start_days[-1]):
            raise TimeError("leap-second table expiry must follow its last entry")

    @classmethod
    def from_entries(
        cls,
        entries: list[tuple[int, int, int, int]],
        expires: tuple[int, int, int],
    ) -> LeapSecondTable:
        """Build a table from ``(year, month, day, tai_minus_utc)`` rows and an expiry date."""
        if not entries:
            raise TimeError("leap-second table is empty")
        ymd = np.array([e[:3] for e in entries], dtype=np.int64)
        start = days_from_civil(ymd[:, 0], ymd[:, 1], ymd[:, 2])
        offsets = np.array([e[3] for e in entries], dtype=np.int64)
        expires_day = int(days_from_civil(*expires))
        return cls(start, offsets, expires_day)

    @property
    def tai_starts(self) -> IntArray:
        """Whole seconds since 2000-01-01T00:00:00 (TAI label) at which each offset starts."""
        starts: IntArray = self.start_days * SECONDS_PER_DAY + self.offsets_s
        return starts


# IERS Bulletin C / IANA leap-seconds.list. List expires 2027-06-28.
_BUILTIN_ENTRIES: list[tuple[int, int, int, int]] = [
    (1972, 1, 1, 10),
    (1972, 7, 1, 11),
    (1973, 1, 1, 12),
    (1974, 1, 1, 13),
    (1975, 1, 1, 14),
    (1976, 1, 1, 15),
    (1977, 1, 1, 16),
    (1978, 1, 1, 17),
    (1979, 1, 1, 18),
    (1980, 1, 1, 19),
    (1981, 7, 1, 20),
    (1982, 7, 1, 21),
    (1983, 7, 1, 22),
    (1985, 7, 1, 23),
    (1988, 1, 1, 24),
    (1990, 1, 1, 25),
    (1991, 1, 1, 26),
    (1992, 7, 1, 27),
    (1993, 7, 1, 28),
    (1994, 7, 1, 29),
    (1996, 1, 1, 30),
    (1997, 7, 1, 31),
    (1999, 1, 1, 32),
    (2006, 1, 1, 33),
    (2009, 1, 1, 34),
    (2012, 7, 1, 35),
    (2015, 7, 1, 36),
    (2017, 1, 1, 37),
]


@functools.cache
def builtin_leap_table() -> LeapSecondTable:
    """Return the leap-second table shipped with this release."""
    return LeapSecondTable.from_entries(_BUILTIN_ENTRIES, expires=(2027, 6, 28))


def utc_to_tai(
    civil_day: ArrayLike,
    sec_of_day: ArrayLike,
    table: LeapSecondTable,
    allow_extrapolation: bool = False,
) -> tuple[IntArray, FloatArray]:
    """Convert a UTC calendar label to TAI (J2000 form).

    On a leap-second day ``sec_of_day`` may be in ``[86400, 86401)`` (23:59:60).

    Raises:
        TimeError: For UTC before 1972-01-01, for dates past the table expiry unless
            ``allow_extrapolation`` is set, or for an invalid ``sec_of_day``.
    """
    cd, s = np.broadcast_arrays(_i64(civil_day), _f64(sec_of_day))
    idx = np.searchsorted(table.start_days, cd, side="right") - 1
    if np.any(idx < 0):
        raise TimeError("UTC before 1972-01-01 is not supported (no leap-second definition)")
    if not allow_extrapolation and np.any(cd >= table.expires_day):
        raise TimeError(
            "UTC date is past the leap-second table expiry; "
            "pass allow_extrapolation=True to assume no further leap seconds"
        )
    n = table.start_days.size
    off = table.offsets_s[idx]
    nxt = np.minimum(idx + 1, n - 1)
    inserted = np.where(
        (idx + 1 < n) & (table.start_days[nxt] == cd + 1),
        table.offsets_s[nxt] - off,
        0,
    )
    limit = SECONDS_PER_DAY + np.maximum(inserted, 0)
    if np.any(~np.isfinite(s) | (s < 0) | (s >= limit)):
        raise TimeError("seconds of day must be in [0, 86400), or [0, 86401) on a leap-second day")
    return normalize(cd, s + off - HALF_DAY_S)


def tai_to_utc(
    days: ArrayLike,
    seconds: ArrayLike,
    table: LeapSecondTable,
    allow_extrapolation: bool = False,
) -> tuple[IntArray, FloatArray]:
    """Convert TAI (J2000 form) to a UTC calendar label ``(civil_day, sec_of_day)``.

    Inside a leap second the result has ``sec_of_day`` in ``[86400, 86401)`` on the
    day that ends with the leap second.

    Raises:
        TimeError: For instants before 1972-01-01 UTC or past the table expiry (unless
            ``allow_extrapolation`` is set).
    """
    d, s = normalize(days, seconds)
    t_int = d * SECONDS_PER_DAY + np.floor(s).astype(np.int64) + HALF_DAY_S
    idx = np.searchsorted(table.tai_starts, t_int, side="right") - 1
    if np.any(idx < 0):
        raise TimeError("TAI instant precedes 1972-01-01 UTC, which has no leap-second definition")
    expiry_tai = table.expires_day * SECONDS_PER_DAY + int(table.offsets_s[-1])
    if not allow_extrapolation and np.any(t_int >= expiry_tai):
        raise TimeError(
            "instant is past the leap-second table expiry; "
            "pass allow_extrapolation=True to assume no further leap seconds"
        )
    n = table.start_days.size
    off = table.offsets_s[idx]
    cd, sod = normalize(d, s + HALF_DAY_S - off)
    nxt = np.minimum(idx + 1, n - 1)
    leap = (idx + 1 < n) & (cd >= table.start_days[nxt])
    return np.where(leap, cd - 1, cd), np.where(leap, sod + SECONDS_PER_DAY, sod)


# --------------------------------------------------------------------------------------
# TT, GPS
# --------------------------------------------------------------------------------------
def tt_from_tai(days: ArrayLike, seconds: ArrayLike) -> tuple[IntArray, FloatArray]:
    """TT = TAI + 32.184 s."""
    return normalize(days, _f64(seconds) + TT_MINUS_TAI_S)


def tai_from_tt(days: ArrayLike, seconds: ArrayLike) -> tuple[IntArray, FloatArray]:
    """TAI = TT - 32.184 s."""
    return normalize(days, _f64(seconds) - TT_MINUS_TAI_S)


def gps_from_tai(days: ArrayLike, seconds: ArrayLike) -> tuple[IntArray, FloatArray]:
    """GPS time = TAI - 19 s."""
    return normalize(days, _f64(seconds) - TAI_MINUS_GPS_S)


def tai_from_gps(days: ArrayLike, seconds: ArrayLike) -> tuple[IntArray, FloatArray]:
    """TAI = GPS time + 19 s."""
    return normalize(days, _f64(seconds) + TAI_MINUS_GPS_S)


# --------------------------------------------------------------------------------------
# TDB - TT
# --------------------------------------------------------------------------------------
# Fairhead & Bretagnon (1990) series for the geocentric TDB-TT, as tabulated in the
# SOFA/ERFA function dtdb (truncated here to terms of about 0.1 microsecond and above).
# Each row: amplitude [s], frequency [rad / Julian millennium], phase [rad].
_FB0: tuple[tuple[float, float, float], ...] = (
    (1656.674564e-6, 6283.075849991, 6.240054195),
    (22.417471e-6, 5753.384884897, 4.296977442),
    (13.839792e-6, 12566.151699983, 6.196904410),
    (4.770086e-6, 529.690965095, 0.444401603),
    (4.676740e-6, 6069.776754553, 4.021195093),
    (2.256707e-6, 213.299095438, 5.543113262),
    (1.694205e-6, -3.523118349, 5.025132748),
    (1.554905e-6, 77713.771467920, 5.198467090),
    (1.276839e-6, 7860.419392439, 5.988822341),
    (1.193379e-6, 5223.693919802, 3.649823730),
    (1.115322e-6, 3930.209696220, 1.422745069),
    (0.794185e-6, 11506.769769794, 2.322313077),
    (0.600309e-6, 1577.343542448, 2.678271909),
    (0.496817e-6, 6208.294251424, 5.696701824),
    (0.486306e-6, 5884.926846583, 0.520007179),
    (0.468597e-6, 6244.942814354, 5.866398759),
    (0.447061e-6, 26.298319800, 3.615796498),
    (0.435206e-6, -398.149003408, 4.349338347),
    (0.432392e-6, 74.781598567, 2.435898309),
    (0.375510e-6, 5507.553238667, 4.103476804),
    (0.243085e-6, -775.522611324, 3.651837925),
    (0.230685e-6, 5856.477659115, 4.773852582),
    (0.203747e-6, 12036.460734888, 4.333987818),
    (0.173435e-6, 18849.227549974, 6.153743485),
    (0.159080e-6, 10977.078804699, 1.890075226),
    (0.143935e-6, -796.298006816, 5.957517795),
    (0.137927e-6, 11790.629088659, 1.135934669),
    (0.119979e-6, 38.133035638, 4.551585768),
    (0.118971e-6, 5486.777843175, 1.914547226),
    (0.116120e-6, 1059.381930189, 0.873504123),
)
_FB1: tuple[tuple[float, float, float], ...] = (
    (102.156724e-6, 6283.075849991, 4.249032005),
    (1.706807e-6, 12566.151699983, 4.205904248),
    (0.269668e-6, 213.299095438, 3.400290479),
    (0.265919e-6, 529.690965095, 5.836047367),
    (0.210568e-6, -3.523118349, 6.262738348),
    (0.077996e-6, 5223.693919802, 4.670344204),
)
_FB2: tuple[tuple[float, float, float], ...] = ((4.322990e-6, 6283.075849991, 2.642893748),)


def _series(terms: tuple[tuple[float, float, float], ...], t: FloatArray) -> FloatArray:
    a = np.array([r[0] for r in terms])
    w = np.array([r[1] for r in terms])
    p = np.array([r[2] for r in terms])
    out: FloatArray = np.sum(a * np.sin(np.multiply.outer(t, w) + p), axis=-1)
    return out


def tdb_minus_tt(days: ArrayLike, seconds: ArrayLike) -> FloatArray:
    """Return geocentric TDB-TT in seconds for TT given in J2000 form.

    Fairhead & Bretagnon (1990) series as used by SOFA ``iauDtdb``, truncated to terms
    >= ~0.1 microsecond, geocentre only (the diurnal topocentric term, <= 2 microseconds,
    is not included).

    Args:
        days: TT days since J2000.
        seconds: TT seconds of day.

    Returns:
        TDB-TT in seconds.
    """
    t = (_f64(days) + _f64(seconds) / SECONDS_PER_DAY) / 365250.0
    out: FloatArray = _series(_FB0, t) + t * _series(_FB1, t) + t * t * _series(_FB2, t)
    return out


def tdb_from_tt(days: ArrayLike, seconds: ArrayLike) -> tuple[IntArray, FloatArray]:
    """TDB = TT + (TDB-TT)."""
    return normalize(days, _f64(seconds) + tdb_minus_tt(days, seconds))


def tt_from_tdb(days: ArrayLike, seconds: ArrayLike) -> tuple[IntArray, FloatArray]:
    """Invert :func:`tdb_from_tt` by fixed-point iteration (converges to < 1e-15 s)."""
    s = _f64(seconds)
    corr = tdb_minus_tt(days, s)
    for _ in range(2):
        corr = tdb_minus_tt(days, s - corr)
    return normalize(days, s - corr)
