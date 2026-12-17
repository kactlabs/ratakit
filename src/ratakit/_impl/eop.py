"""Private Earth-orientation-parameter kernels: file parsers and Lagrange interpolation."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit._impl import timescales as ts
from ratakit.errors import DataError, RatakitWarning, TimeError

FloatArray = NDArray[np.float64]

_MJD_AT_CIVIL_J2000 = 51544  # MJD of 2000-01-01T00:00 UTC


class EopValues(NamedTuple):
    """Interpolated Earth orientation parameters, one entry per query epoch."""

    xp_arcsec: FloatArray
    yp_arcsec: FloatArray
    ut1_minus_utc_s: FloatArray
    lod_ms: FloatArray
    dx_mas: FloatArray
    dy_mas: FloatArray


@dataclass(frozen=True, eq=False)
class EopTable:
    """Daily IERS Earth orientation parameters at 0h UTC.

    Attributes:
        mjd: Modified Julian Dates (UTC, integer days), strictly increasing.
        xp_arcsec: Polar motion x [arcsec].
        yp_arcsec: Polar motion y [arcsec].
        ut1_minus_utc_s: UT1-UTC [s].
        lod_ms: Excess length of day [ms]. Rows without a published value hold 0.
        dx_mas: Celestial pole offset dX (IAU 2006/2000A) [mas]. Rows without a published
            value hold 0, the expected value of an unpredictable correction.
        dy_mas: Celestial pole offset dY [mas]. Same convention as ``dx_mas``.
        predicted: True where IERS flags the polar motion / UT1 values as predictions.
    """

    mjd: FloatArray
    xp_arcsec: FloatArray
    yp_arcsec: FloatArray
    ut1_minus_utc_s: FloatArray
    lod_ms: FloatArray
    dx_mas: FloatArray
    dy_mas: FloatArray
    predicted: NDArray[np.bool_]

    def __post_init__(self) -> None:
        """Validate the table."""
        n = self.mjd.shape[0]
        for arr in (
            self.xp_arcsec,
            self.yp_arcsec,
            self.ut1_minus_utc_s,
            self.lod_ms,
            self.dx_mas,
            self.dy_mas,
            self.predicted,
        ):
            if arr.shape != (n,):
                raise DataError("EOP columns must be 1-D arrays of equal length")
        if n < 2:
            raise DataError("EOP table needs at least 2 rows")
        if np.any(np.diff(self.mjd) <= 0):
            raise DataError("EOP dates must be strictly increasing")

    @property
    def first_mjd(self) -> float:
        """First tabulated MJD."""
        return float(self.mjd[0])

    @property
    def last_mjd(self) -> float:
        """Last tabulated MJD (end of the published predictions)."""
        return float(self.mjd[-1])

    @property
    def last_observed_mjd(self) -> float:
        """Last MJD whose polar motion and UT1-UTC are observed rather than predicted."""
        observed = self.mjd[~self.predicted]
        return float(observed[-1]) if observed.size else float("nan")

    def interpolate(
        self,
        mjd_utc: ArrayLike,
        leap: ts.LeapSecondTable,
        points: int = 4,
    ) -> EopValues:
        """Lagrange-interpolate the parameters at UTC Modified Julian Dates.

        UT1-UTC jumps at each leap second, so it is interpolated as the continuous
        UT1-TAI and converted back with the TAI-UTC value of the query day.

        Args:
            mjd_utc: Query times as UTC MJD (fractional days).
            leap: Leap-second table used to remove and restore the TAI-UTC steps.
            points: Number of Lagrange nodes (default 4, as Orekit).

        Returns:
            Interpolated parameters. Queries after the last tabulated day receive the
            last row's values and a :class:`RatakitWarning` is emitted.

        Raises:
            DataError: For queries before the first tabulated day or an invalid ``points``.
        """
        if points < 2:
            raise DataError("Lagrange interpolation needs at least 2 points")
        if points > self.mjd.shape[0]:
            raise DataError("more interpolation points requested than table rows")
        q = np.atleast_1d(np.asarray(mjd_utc, dtype=np.float64))
        if np.any(~np.isfinite(q)):
            raise DataError("query MJD must be finite")
        if np.any(q < self.first_mjd):
            raise DataError(f"EOP data starts at MJD {self.first_mjd:.0f}; requested earlier time")
        if np.any(q > self.last_mjd):
            warnings.warn(
                f"EOP requested beyond the last tabulated day (MJD {self.last_mjd:.0f}); "
                "using the last values. Call ratakit.data.update() for newer data.",
                RatakitWarning,
                stacklevel=3,
            )
            q = np.minimum(q, self.last_mjd)

        ut1_tai = self.ut1_minus_utc_s - tai_minus_utc(self.mjd, leap)
        channels = np.stack(
            [self.xp_arcsec, self.yp_arcsec, ut1_tai, self.lod_ms, self.dx_mas, self.dy_mas]
        )
        n = self.mjd.shape[0]
        j = np.searchsorted(self.mjd, q, side="right") - 1
        start = np.clip(j - (points - 1) // 2, 0, n - points)
        idx = start[:, None] + np.arange(points)  # (N, p)
        nodes = self.mjd[idx]
        weights = np.ones_like(nodes)
        for k in range(points):
            for m in range(points):
                if m != k:
                    weights[:, k] *= (q - nodes[:, m]) / (nodes[:, k] - nodes[:, m])
        out = np.einsum("np,cnp->cn", weights, channels[:, idx])
        ut1_utc = out[2] + tai_minus_utc(q, leap)
        return EopValues(out[0], out[1], ut1_utc, out[3], out[4], out[5])


def tai_minus_utc(mjd: ArrayLike, leap: ts.LeapSecondTable) -> FloatArray:
    """TAI-UTC [s] for the UTC civil day containing each MJD (last value past the table)."""
    civil = np.floor(np.asarray(mjd, dtype=np.float64)).astype(np.int64) - _MJD_AT_CIVIL_J2000
    idx = np.searchsorted(leap.start_days, civil, side="right") - 1
    if np.any(idx < 0):
        raise DataError("EOP query precedes the leap-second table (1972-01-01)")
    out: FloatArray = leap.offsets_s[idx].astype(np.float64)
    return out


def _field(line: str, start: int, stop: int) -> str:
    return line[start:stop].strip()


def parse_finals2000a(text: str) -> EopTable:
    """Parse an IERS ``finals2000A`` (all/daily/data) file.

    Fixed-width columns (1-based): MJD 8-15, polar-motion flag 17, x 19-27, y 38-46,
    UT1-UTC 59-68, LOD 80-86, dX 98-106, dY 117-125. Rows with no polar-motion value
    (date-only prediction placeholders) are skipped. Missing LOD, dX and dY are stored as 0.

    Raises:
        DataError: For malformed rows (with the line number) or an empty file.
    """
    rows: list[tuple[float, float, float, float, float, float, float, bool]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not _field(line, 18, 27):
            continue
        try:
            y = _field(line, 37, 46)
            ut1 = _field(line, 58, 68)
            if not y or not ut1:
                raise ValueError("missing y or UT1-UTC")
            rows.append(
                (
                    float(_field(line, 7, 15)),
                    float(_field(line, 18, 27)),
                    float(y),
                    float(ut1),
                    float(_field(line, 79, 86) or 0.0),
                    float(_field(line, 97, 106) or 0.0),
                    float(_field(line, 116, 125) or 0.0),
                    line[16:17] == "P",
                )
            )
        except ValueError as exc:
            raise DataError(f"finals2000A line {number}: {exc}") from exc
    if not rows:
        raise DataError("finals2000A file contains no EOP rows")
    cols = list(zip(*rows, strict=True))
    return EopTable(
        mjd=np.array(cols[0]),
        xp_arcsec=np.array(cols[1]),
        yp_arcsec=np.array(cols[2]),
        ut1_minus_utc_s=np.array(cols[3]),
        lod_ms=np.array(cols[4]),
        dx_mas=np.array(cols[5]),
        dy_mas=np.array(cols[6]),
        predicted=np.array(cols[7], dtype=np.bool_),
    )


_LEAP_ROW = re.compile(r"^\s*(\d+(?:\.\d+)?)\s+(\d{1,2})\s+(\d{1,2})\s+(\d{4})\s+(\d+)\s*$")
_LEAP_EXPIRES = re.compile(r"File expires on\s+(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})")


def _month_number(name: str) -> int:
    for fmt in ("%B", "%b"):
        try:
            return datetime.strptime(name, fmt).month
        except ValueError:
            continue
    raise ValueError(f"unknown month name {name!r}")


def parse_leap_second_dat(text: str) -> ts.LeapSecondTable:
    """Parse the IERS ``Leap_Second.dat`` file.

    Data rows are ``MJD day month year TAI-UTC``. The expiry date is read from the header
    line ``File expires on D Month YYYY``.

    Raises:
        DataError: If rows are malformed, the MJD and date disagree, or the expiry is missing.
    """
    entries: list[tuple[int, int, int, int]] = []
    expires: tuple[int, int, int] | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("#"):
            m = _LEAP_EXPIRES.search(line)
            if m:
                try:
                    expires = (int(m.group(3)), _month_number(m.group(2)), int(m.group(1)))
                except ValueError as exc:
                    raise DataError(f"Leap_Second.dat line {number}: {exc}") from exc
            continue
        if not line.strip():
            continue
        m = _LEAP_ROW.match(line)
        if m is None:
            raise DataError(f"Leap_Second.dat line {number}: cannot parse {line.strip()!r}")
        mjd, day, month, year, offset = (
            float(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
        if int(ts.days_from_civil(year, month, day)) + _MJD_AT_CIVIL_J2000 != mjd:
            raise DataError(f"Leap_Second.dat line {number}: MJD {mjd} does not match the date")
        entries.append((year, month, day, offset))
    if not entries:
        raise DataError("Leap_Second.dat contains no leap-second rows")
    if expires is None:
        raise DataError("Leap_Second.dat has no 'File expires on' header line")
    try:
        return ts.LeapSecondTable.from_entries(entries, expires)
    except TimeError as exc:
        raise DataError(f"invalid leap-second table: {exc}") from exc
