"""Two-line element sets: parsing, validation and formatting.

Format reference: https://celestrak.org/NORAD/documentation/tle-fmt.php (columns are 1-based).
Errors are :class:`~ratakit.errors.TleError` messages that name the line and column.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from ratakit._impl import timescales as ts
from ratakit.errors import TimeError, TleError
from ratakit.time import Epoch

__all__ = ["Tle", "parse_tle_file"]

_LINE_LENGTH = 69
_EXP_FIELD = re.compile(r"^([+-]?)(\d{5})([+-]\d)$")
# 1-based columns that must be blank
_BLANKS = {1: (2, 9, 18, 33, 44, 53, 62, 64), 2: (2, 8, 17, 26, 34, 43, 52)}


def _checksum(text: str) -> int:
    """Modulo-10 checksum: digits count their value, minus signs count 1."""
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in text) % 10


def _cols(first: int, last: int) -> str:
    return f"column {first}" if first == last else f"columns {first}-{last}"


def _fail(line: int, first: int, last: int, message: str) -> TleError:
    return TleError(f"TLE line {line}, {_cols(first, last)}: {message}")


def _field(text: str, first: int, last: int) -> str:
    return text[first - 1 : last]


def _int(text: str, line: int, first: int, last: int, what: str) -> int:
    raw = _field(text, first, last).strip()
    if not re.fullmatch(r"\d+", raw):
        raise _fail(line, first, last, f"{what} must be digits, got {raw!r}")
    return int(raw)


def _int_or_blank(text: str, line: int, first: int, last: int, what: str) -> int:
    """Parse an integer field that real-world TLEs sometimes leave blank (blank means 0)."""
    if not _field(text, first, last).strip():
        return 0
    return _int(text, line, first, last, what)


def _float(text: str, line: int, first: int, last: int, what: str) -> float:
    raw = _field(text, first, last).strip()
    try:
        value = float(raw)
    except ValueError:
        raise _fail(line, first, last, f"{what} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise _fail(line, first, last, f"{what} must be finite")
    return value


def _exp_value(text: str, line: int, first: int, last: int, what: str) -> float:
    """Parse a field with an implied leading decimal point and an exponent, e.g. ``-11606-4``."""
    raw = _field(text, first, last).strip()
    m = _EXP_FIELD.match(raw)
    if m is None:
        raise _fail(line, first, last, f"{what} must look like '-11606-4', got {raw!r}")
    sign = -1.0 if m.group(1) == "-" else 1.0
    return sign * int(m.group(2)) / 1e5 * 10.0 ** int(m.group(3))


def _range(value: float, lo: float, hi: float, line: int, first: int, last: int, what: str) -> None:
    if not lo <= value < hi:
        raise _fail(line, first, last, f"{what} {value} is outside [{lo}, {hi})")


def _format_signed_fraction(value: float, what: str) -> str:
    """Format ``-.00000023`` style fields (10 characters)."""
    if abs(value) >= 1.0:
        raise TleError(f"{what} {value} cannot be written in the TLE format")
    sign = "-" if value < 0 else " "
    return sign + f"{abs(value):.8f}"[1:]


def _format_exponent(value: float, what: str) -> str:
    """Format an implied-decimal exponent field such as `` 28098-4`` (8 characters)."""
    if value == 0.0:
        return " 00000-0"
    sign = "-" if value < 0 else " "
    exponent = math.floor(math.log10(abs(value))) + 1
    digits = round(abs(value) / 10.0**exponent * 1e5)
    if digits >= 100000:
        digits //= 10
        exponent += 1
    if exponent < -9:  # below the smallest representable magnitude: physically zero
        return " 00000-0"
    if exponent > 9:
        raise TleError(f"{what} {value} is outside the range of the TLE format")
    return f"{sign}{digits:05d}{'-' if exponent < 0 else '+'}{abs(exponent)}"


@dataclass(frozen=True)
class Tle:
    """A parsed two-line element set.

    Attributes:
        satellite_number: NORAD catalogue number.
        epoch: Epoch of the elements (UTC).
        inclination_deg: Inclination [deg].
        raan_deg: Right ascension of the ascending node [deg].
        eccentricity: Eccentricity (dimensionless).
        argp_deg: Argument of perigee [deg].
        mean_anomaly_deg: Mean anomaly [deg].
        mean_motion_rev_per_day: Mean motion [rev/day].
        bstar_per_earth_radius: B* drag term [1/earth radii].
        mean_motion_dot_rev_per_day2: First derivative of mean motion divided by two, as
            printed in the TLE [rev/day^2].
        mean_motion_ddot_rev_per_day3: Second derivative of mean motion divided by six, as
            printed in the TLE [rev/day^3].
        classification: ``U`` unclassified, ``C`` classified or ``S`` secret.
        international_designator: Launch year, launch number and piece, e.g. ``58002B``.
        ephemeris_type: Ephemeris type (0 for SGP4/SDP4).
        element_set_number: Element set number.
        revolution_number: Revolution number at epoch.
        name: Optional object name (line 0 of a three-line set).
    """

    satellite_number: int
    epoch: Epoch
    inclination_deg: float
    raan_deg: float
    eccentricity: float
    argp_deg: float
    mean_anomaly_deg: float
    mean_motion_rev_per_day: float
    bstar_per_earth_radius: float = 0.0
    mean_motion_dot_rev_per_day2: float = 0.0
    mean_motion_ddot_rev_per_day3: float = 0.0
    classification: str = "U"
    international_designator: str = ""
    ephemeris_type: int = 0
    element_set_number: int = 0
    revolution_number: int = 0
    name: str | None = None

    def __post_init__(self) -> None:
        """Validate the ranges of the elements."""
        checks = (
            (0 <= self.satellite_number <= 99999, "satellite number must be 0-99999"),
            (0.0 <= self.inclination_deg <= 180.0, "inclination must be within [0, 180] deg"),
            (0.0 <= self.raan_deg < 360.0, "RAAN must be within [0, 360) deg"),
            (0.0 <= self.eccentricity < 1.0, "eccentricity must be within [0, 1)"),
            (0.0 <= self.argp_deg < 360.0, "argument of perigee must be within [0, 360) deg"),
            (0.0 <= self.mean_anomaly_deg < 360.0, "mean anomaly must be within [0, 360) deg"),
            (self.mean_motion_rev_per_day > 0.0, "mean motion must be positive"),
            (len(self.classification) == 1, "classification must be one character"),
            (0 <= self.element_set_number <= 9999, "element set number must be 0-9999"),
            (0 <= self.revolution_number <= 99999, "revolution number must be 0-99999"),
            (0 <= self.ephemeris_type <= 9, "ephemeris type must be 0-9"),
            (len(self.international_designator) <= 8, "international designator is too long"),
        )
        for ok, message in checks:
            if not ok:
                raise TleError(message)

    @classmethod
    def from_lines(
        cls, line1: str, line2: str, name: str | None = None, *, verify_checksum: bool = True
    ) -> Tle:
        """Parse the two data lines of a TLE.

        Args:
            line1: First data line (69 characters, starting with ``1``).
            line2: Second data line (69 characters, starting with ``2``).
            name: Optional object name.
            verify_checksum: Check the modulo-10 checksum in column 69 (default). Disable only
                for legacy data known to carry wrong checksums.

        Raises:
            TleError: For wrong lengths, bad checksums, blank-column violations, malformed or
                out-of-range numbers. The message names the line and column.
        """
        l1 = _validate_line(line1, 1, verify_checksum)
        l2 = _validate_line(line2, 2, verify_checksum)
        satnum = _int(l1, 1, 3, 7, "satellite number")
        if _int(l2, 2, 3, 7, "satellite number") != satnum:
            raise _fail(2, 3, 7, f"satellite number differs from line 1 ({satnum})")
        classification = _field(l1, 8, 8)
        if classification not in ("U", "C", "S"):
            raise _fail(1, 8, 8, f"classification must be U, C or S, got {classification!r}")
        epoch = _parse_epoch(l1)
        ecc_digits = _field(l2, 27, 33)
        if not re.fullmatch(r"\d{7}", ecc_digits):
            raise _fail(2, 27, 33, f"eccentricity must be 7 digits, got {ecc_digits!r}")
        inclination = _float(l2, 2, 9, 16, "inclination")
        raan = _float(l2, 2, 18, 25, "RAAN")
        argp = _float(l2, 2, 35, 42, "argument of perigee")
        mean_anomaly = _float(l2, 2, 44, 51, "mean anomaly")
        mean_motion = _float(l2, 2, 53, 63, "mean motion")
        if not 0.0 <= inclination <= 180.0:
            raise _fail(2, 9, 16, f"inclination {inclination} is outside [0, 180]")
        _range(raan, 0.0, 360.0, 2, 18, 25, "RAAN")
        _range(argp, 0.0, 360.0, 2, 35, 42, "argument of perigee")
        _range(mean_anomaly, 0.0, 360.0, 2, 44, 51, "mean anomaly")
        if not mean_motion > 0.0:
            raise _fail(2, 53, 63, f"mean motion must be positive, got {mean_motion}")
        return cls(
            satellite_number=satnum,
            epoch=epoch,
            inclination_deg=inclination,
            raan_deg=raan,
            eccentricity=int(ecc_digits) / 1e7,
            argp_deg=argp,
            mean_anomaly_deg=mean_anomaly,
            mean_motion_rev_per_day=mean_motion,
            bstar_per_earth_radius=_exp_value(l1, 1, 54, 61, "B* drag term"),
            mean_motion_dot_rev_per_day2=_float(l1, 1, 34, 43, "first derivative of mean motion"),
            mean_motion_ddot_rev_per_day3=_exp_value(
                l1, 1, 45, 52, "second derivative of mean motion"
            ),
            classification=classification,
            international_designator=_field(l1, 10, 17).strip(),
            ephemeris_type=_int_or_blank(l1, 1, 63, 63, "ephemeris type"),
            element_set_number=_int_or_blank(l1, 1, 65, 68, "element set number"),
            revolution_number=_int_or_blank(l2, 2, 64, 68, "revolution number"),
            name=name,
        )

    def to_lines(self) -> tuple[str, str]:
        """Format the two data lines, with checksums.

        Raises:
            TleError: If a value cannot be written in the fixed-width format.
        """
        year, doy_text = self._epoch_fields()
        intl = f"{self.international_designator:<8s}"
        ndot = _format_signed_fraction(self.mean_motion_dot_rev_per_day2, "mean motion derivative")
        nddot = _format_exponent(self.mean_motion_ddot_rev_per_day3, "second derivative")
        bstar = _format_exponent(self.bstar_per_earth_radius, "B*")
        body1 = (
            f"1 {self.satellite_number:05d}{self.classification} {intl} {year % 100:02d}{doy_text}"
            f" {ndot} {nddot} {bstar}"
            f" {self.ephemeris_type:1d} {self.element_set_number:4d}"
        )
        ecc = round(self.eccentricity * 1e7)
        body2 = (
            f"2 {self.satellite_number:05d} {self.inclination_deg:8.4f} {self.raan_deg:8.4f}"
            f" {ecc:07d} {self.argp_deg:8.4f} {self.mean_anomaly_deg:8.4f}"
            f" {self.mean_motion_rev_per_day:11.8f}{self.revolution_number:5d}"
        )
        return body1 + str(_checksum(body1)), body2 + str(_checksum(body2))

    def _epoch_fields(self) -> tuple[int, str]:
        """Return the 4-digit year and the ``DDD.DDDDDDDD`` day-of-year text of the epoch."""
        try:
            iso = self.epoch.to_iso(digits=9)
        except TimeError as exc:
            raise TleError(f"epoch cannot be written as UTC: {exc}") from exc
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\.(\d{9})Z", iso)
        if m is None:  # pragma: no cover - to_iso always matches
            raise TleError(f"unexpected epoch format {iso!r}")
        year, month, day, hh, mm, ss, ns = (int(g) for g in m.groups())
        if ss >= 60:
            raise TleError("an epoch inside a leap second cannot be written as a TLE")
        doy0 = int(ts.days_from_civil(year, month, day)) - int(ts.days_from_civil(year, 1, 1))
        sod_ns = ((hh * 60 + mm) * 60 + ss) * 10**9 + ns
        units = doy0 * 10**8 + round(sod_ns * 10**8 / (86400 * 10**9))
        doy0, frac = divmod(units, 10**8)
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        if doy0 >= (366 if leap else 365):
            year, doy0 = year + 1, doy0 - (366 if leap else 365)
        return year, f"{doy0 + 1:03d}.{frac:08d}"


def _validate_line(line: str, number: int, verify_checksum: bool = True) -> str:
    text = line.rstrip()
    if len(text) != _LINE_LENGTH:
        raise _fail(
            number,
            min(len(text), _LINE_LENGTH) + 1 if len(text) < _LINE_LENGTH else _LINE_LENGTH + 1,
            _LINE_LENGTH if len(text) < _LINE_LENGTH else len(text),
            f"line has {len(text)} characters, expected {_LINE_LENGTH}",
        )
    if text[0] != str(number):
        raise _fail(number, 1, 1, f"line must start with '{number}', got {text[0]!r}")
    for col in _BLANKS[number]:
        if text[col - 1] != " ":
            raise _fail(number, col, col, f"expected a blank, got {text[col - 1]!r}")
    given = text[68]
    if not given.isdigit():
        raise _fail(number, 69, 69, f"checksum must be a digit, got {given!r}")
    expected = _checksum(text[:68])
    if verify_checksum and int(given) != expected:
        raise _fail(number, 69, 69, f"checksum is {given}, expected {expected}")
    return text


def _parse_epoch(line1: str) -> Epoch:
    yy = _int(line1, 1, 19, 20, "epoch year")
    year = 2000 + yy if yy < 57 else 1900 + yy
    raw = _field(line1, 21, 32).strip()
    try:
        doy = Decimal(raw)
    except InvalidOperation:
        raise _fail(1, 21, 32, f"epoch day must be a number, got {raw!r}") from None
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    if not 1 <= doy < (367 if leap else 366):
        raise _fail(1, 21, 32, f"epoch day {raw} is outside year {year}")
    whole = int(doy)
    civil = int(ts.days_from_civil(year, 1, 1)) + whole - 1
    y, month, day = (int(v) for v in ts.civil_from_days(civil))
    seconds_of_day = float((doy - whole) * 86400)
    hour, rest = divmod(seconds_of_day, 3600.0)
    minute, second = divmod(rest, 60.0)
    try:
        return Epoch.from_calendar(y, month, day, int(hour), int(minute), second)
    except TimeError as exc:
        raise _fail(1, 19, 32, f"epoch is not a valid UTC time: {exc}") from exc


_NAME_PREFIX = re.compile(r"^0 ")


def parse_tle_file(text: str, *, verify_checksum: bool = True) -> list[Tle]:
    """Parse two-line or three-line (named) TLE text into one :class:`Tle` per object.

    Blank lines are ignored. A line that is not a data line starts a new object and is taken
    as its name (a leading ``0 `` from Space-Track three-line sets is removed).

    Args:
        text: The TLE text.
        verify_checksum: See :meth:`Tle.from_lines`.

    Raises:
        TleError: For malformed sets. The message names the object number and the line.
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    out: list[Tle] = []
    i = 0
    while i < len(lines):
        name: str | None = None
        if not lines[i].startswith("1 "):
            name = _NAME_PREFIX.sub("", lines[i]).strip()
            i += 1
        if (
            i + 1 >= len(lines)
            or not lines[i].startswith("1 ")
            or not lines[i + 1].startswith("2 ")
        ):
            raise TleError(
                f"object {len(out) + 1}: expected TLE lines '1 ...' and '2 ...'"
                f"{f' after name {name!r}' if name else ''}"
            )
        try:
            out.append(
                Tle.from_lines(lines[i], lines[i + 1], name, verify_checksum=verify_checksum)
            )
        except TleError as exc:
            raise TleError(f"object {len(out) + 1}: {exc}") from exc
        i += 2
    return out
