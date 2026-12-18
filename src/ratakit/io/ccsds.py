"""CCSDS Orbit Data Messages in KVN format: OEM (ephemeris) and OPM (parameters).

Reference: CCSDS 502.0-B-3, "Orbit Data Messages", Blue Book, 2023. Versions 2.0 and 3.0 are
read; the version stored in the message is written back.

Values are held in SI units (m, m/s, m/s^2, rad, kg, m^2, m^3/s^2) and converted from and to
the CCSDS units (km, km/s, km/s^2, deg, km**3/s**2) on reading and writing. Epochs are parsed in
the message's ``TIME_SYSTEM`` (UTC, TAI, TT, TDB or GPS); both ``YYYY-MM-DDThh:mm:ss.fff`` and
day-of-year ``YYYY-DDDThh:mm:ss.fff`` forms are accepted. Units in square brackets are optional;
when present they must be the CCSDS units for the keyword.

Reference frames and centres are kept as the strings found in the message, so any message can
be read. :meth:`OemSegment.to_states` and :meth:`Opm.to_state` convert to Ratakit frames for
Earth-centred messages: ``GCRF``, ``EME2000`` (or ``J2000``), ``ICRF`` (taken as GCRF axes at the
Earth's centre), ``TEME``, ``TOD``, ``MOD`` and ``ITRF*`` names.

Errors are :class:`~ratakit.errors.CcsdsError` messages that name the line number and, for
missing data, the mandatory keyword.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ratakit._impl import timescales as ts
from ratakit.bodies import EARTH
from ratakit.errors import CcsdsError, TimeError
from ratakit.frames import Frame
from ratakit.orbits import AnomalyType, State, StateArray
from ratakit.time import Epoch, EpochArray, TimeScale

__all__ = [
    "OdmHeader",
    "Oem",
    "OemCovariance",
    "OemMetadata",
    "OemSegment",
    "Opm",
    "OpmCovariance",
    "OpmKeplerian",
    "OpmManeuver",
    "OpmMetadata",
    "OpmSpacecraft",
    "ccsds_frame",
    "read_oem",
    "read_opm",
    "write_oem",
    "write_opm",
]

FloatArray = NDArray[np.float64]

_KM = 1000.0
_SUPPORTED_VERSIONS = ("2.0", "3.0")
_TIME_SYSTEMS = {s.value: s for s in TimeScale}
_FRAMES = {
    "GCRF": Frame.GCRF,
    "ICRF": Frame.GCRF,
    "EME2000": Frame.EME2000,
    "J2000": Frame.EME2000,
    "TEME": Frame.TEME,
    "TOD": Frame.TOD,
    "MOD": Frame.MOD,
}
_FRAME_NAMES = {
    Frame.GCRF: "GCRF",
    Frame.EME2000: "EME2000",
    Frame.TEME: "TEME",
    Frame.TOD: "TOD",
    Frame.MOD: "MOD",
}


def ccsds_frame(name: str) -> Frame:
    """Return the Ratakit frame for a CCSDS ``REF_FRAME`` name of an Earth-centred message.

    Raises:
        CcsdsError: For frames Ratakit does not model.
    """
    key = name.strip().upper()
    if key in _FRAMES:
        return _FRAMES[key]
    if key.startswith("ITRF"):
        return Frame.ITRF
    raise CcsdsError(f"reference frame {name!r} is not supported for conversion to states")


def _frame_name(frame: Frame, ref_frame: str | None) -> str:
    if ref_frame is not None:
        if ccsds_frame(ref_frame) is not frame:
            raise CcsdsError(
                f"ref_frame {ref_frame!r} does not match the states' frame {frame.value}"
            )
        return ref_frame
    if frame is Frame.ITRF:
        raise CcsdsError(
            "pass ref_frame with the ITRF realization to write (for example 'ITRF2014')"
        )
    return _FRAME_NAMES[frame]


def _scale(name: str, line: int, kind: str) -> TimeScale:
    key = name.strip().upper()
    if key not in _TIME_SYSTEMS:
        raise CcsdsError(
            f"{kind} line {line}: TIME_SYSTEM {name!r} is not supported "
            f"(supported: {', '.join(sorted(_TIME_SYSTEMS))})"
        )
    return _TIME_SYSTEMS[key]


# ---------------------------------------------------------------------------------------------
# Epochs
# ---------------------------------------------------------------------------------------------
_EPOCH_RE = re.compile(
    r"^(\d{4})-(?:(\d{2})-(\d{2})|(\d{3}))"
    r"(?:T(\d{2}):(\d{2}):(\d{2}(?:\.\d*)?))?Z?$"
)


def _parse_epoch(text: str, scale: TimeScale, line: int, kind: str) -> Epoch:
    m = _EPOCH_RE.match(text.strip())
    if m is None:
        raise CcsdsError(f"{kind} line {line}: cannot parse epoch {text.strip()!r}")
    year = int(m.group(1))
    if m.group(4) is not None:
        doy = int(m.group(4))
        days_in_year = int(ts.days_from_civil(year + 1, 1, 1) - ts.days_from_civil(year, 1, 1))
        if not 1 <= doy <= days_in_year:
            raise CcsdsError(f"{kind} line {line}: day of year {doy} is outside {year}")
        civil = int(ts.days_from_civil(year, 1, 1)) + doy - 1
        _, month, day = (int(v) for v in ts.civil_from_days(civil))
    else:
        month, day = int(m.group(2)), int(m.group(3))
    hour = int(m.group(5) or 0)
    minute = int(m.group(6) or 0)
    second = float(m.group(7) or 0.0)
    try:
        return Epoch.from_calendar(year, month, day, hour, minute, second, scale)
    except TimeError as exc:
        raise CcsdsError(f"{kind} line {line}: invalid epoch {text.strip()!r}: {exc}") from exc


def _format_epoch(epoch: Epoch, scale: TimeScale, digits: int) -> str:
    text = epoch.to_iso(scale, digits=digits)
    return text[:-1] if text.endswith("Z") else text


# ---------------------------------------------------------------------------------------------
# KVN lines
# ---------------------------------------------------------------------------------------------
_KV_RE = re.compile(r"^([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*$")
_UNIT_RE = re.compile(r"^(.*?)\s*\[([^\]]*)\]$")


@dataclass(frozen=True)
class _Line:
    number: int
    keyword: str  # "COMMENT", a block marker, a KVN keyword, or "" for an OEM data line
    value: str
    unit: str | None


def _lines(text: str, kind: str) -> Iterator[_Line]:
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line == "COMMENT" or line.startswith("COMMENT "):
            yield _Line(number, "COMMENT", line[7:].strip(), None)
            continue
        if line in ("META_START", "META_STOP", "COVARIANCE_START", "COVARIANCE_STOP"):
            yield _Line(number, line, "", None)
            continue
        m = _KV_RE.match(line)
        if m is None:
            if kind == "OEM" and (line[:1].isdigit() or line[:1] in "+-."):
                yield _Line(number, "", line, None)
                continue
            raise CcsdsError(f"{kind} line {number}: expected 'KEYWORD = value', got {line!r}")
        value, unit = m.group(2), None
        u = _UNIT_RE.match(value)
        if u is not None:
            value, unit = u.group(1).strip(), u.group(2).strip()
        yield _Line(number, m.group(1), value, unit)


def _number(line: _Line, kind: str, unit: str | None = None) -> float:
    if unit is not None and line.unit is not None and line.unit.lower() != unit.lower():
        raise CcsdsError(
            f"{kind} line {line.number}: {line.keyword} must be in [{unit}], got [{line.unit}]"
        )
    try:
        value = float(line.value)
    except ValueError:
        raise CcsdsError(
            f"{kind} line {line.number}: {line.keyword} must be a number, got {line.value!r}"
        ) from None
    if not math.isfinite(value):
        raise CcsdsError(f"{kind} line {line.number}: {line.keyword} must be finite")
    return value


class _Block:
    """Keyword values of one KVN block, with duplicate and mandatory-keyword checks."""

    def __init__(self, kind: str, name: str, allowed: Sequence[str]) -> None:
        self.kind = kind
        self.name = name
        self.allowed = set(allowed)
        self.values: dict[str, _Line] = {}
        self.comments: list[str] = []

    def add(self, line: _Line) -> None:
        if line.keyword == "COMMENT":
            self.comments.append(line.value)
            return
        if line.keyword not in self.allowed:
            raise CcsdsError(
                f"{self.kind} line {line.number}: unexpected keyword {line.keyword} in the "
                f"{self.name}"
            )
        if line.keyword in self.values:
            raise CcsdsError(f"{self.kind} line {line.number}: duplicate keyword {line.keyword}")
        self.values[line.keyword] = line

    def require(self, keywords: Sequence[str], end_line: int) -> None:
        for keyword in keywords:
            if keyword not in self.values:
                raise CcsdsError(
                    f"{self.kind} line {end_line}: mandatory keyword {keyword} is missing from the "
                    f"{self.name}"
                )

    def text(self, keyword: str) -> str | None:
        item = self.values.get(keyword)
        return item.value if item is not None else None

    def number(self, keyword: str, unit: str | None = None) -> float | None:
        item = self.values.get(keyword)
        return _number(item, self.kind, unit) if item is not None else None

    def epoch(self, keyword: str, scale: TimeScale) -> Epoch | None:
        item = self.values.get(keyword)
        return _parse_epoch(item.value, scale, item.number, self.kind) if item is not None else None


# ---------------------------------------------------------------------------------------------
# Shared header
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OdmHeader:
    """Header of an orbit data message.

    Attributes:
        version: Format version, ``"2.0"`` or ``"3.0"``.
        creation_date: Creation time (UTC).
        originator: Creating agency or operator.
        message_id: Optional message identifier (version 3.0).
        classification: Optional classification (version 3.0).
        comments: Header comments.
    """

    version: str
    creation_date: Epoch
    originator: str
    message_id: str | None = None
    classification: str | None = None
    comments: tuple[str, ...] = ()


_HEADER_KEYWORDS = ("CREATION_DATE", "ORIGINATOR", "MESSAGE_ID", "CLASSIFICATION")


def _header_block(kind: str) -> _Block:
    return _Block(kind, "header", _HEADER_KEYWORDS)


def _read_version(first: _Line | None, kind: str) -> str:
    keyword = f"CCSDS_{kind}_VERS"
    if first is None or first.keyword != keyword:
        number = first.number if first is not None else 1
        raise CcsdsError(f"{kind} line {number}: the message must start with {keyword}")
    if first.value not in _SUPPORTED_VERSIONS:
        raise CcsdsError(
            f"{kind} line {first.number}: version {first.value!r} is not supported "
            f"(supported: {', '.join(_SUPPORTED_VERSIONS)})"
        )
    return first.value


def _finish_header(block: _Block, version: str, end_line: int) -> OdmHeader:
    block.require(("CREATION_DATE", "ORIGINATOR"), end_line)
    creation = block.epoch("CREATION_DATE", TimeScale.UTC)
    assert creation is not None
    return OdmHeader(
        version,
        creation,
        block.text("ORIGINATOR") or "",
        block.text("MESSAGE_ID"),
        block.text("CLASSIFICATION"),
        tuple(block.comments),
    )


def _write_header(kind: str, header: OdmHeader) -> list[str]:
    out = [f"CCSDS_{kind}_VERS = {header.version}"]
    out += [f"COMMENT {c}" for c in header.comments]
    if header.classification is not None:
        out.append(f"CLASSIFICATION = {header.classification}")
    out.append(f"CREATION_DATE = {_format_epoch(header.creation_date, TimeScale.UTC, 3)}")
    out.append(f"ORIGINATOR = {header.originator}")
    if header.message_id is not None:
        out.append(f"MESSAGE_ID = {header.message_id}")
    return out


def _new_header(originator: str, creation_date: Epoch | None) -> OdmHeader:
    return OdmHeader("3.0", creation_date if creation_date is not None else Epoch.now(), originator)


# ---------------------------------------------------------------------------------------------
# Covariance helpers (lower triangle of the 6x6 matrix, CCSDS units km**2, km**2/s, km**2/s**2)
# ---------------------------------------------------------------------------------------------
_COV_SCALE = np.full((6, 6), _KM * _KM)  # every element: km^2 (per s, per s^2) -> m^2 (...)


def _lower_to_matrix(values: Sequence[float]) -> FloatArray:
    matrix = np.zeros((6, 6))
    k = 0
    for i in range(6):
        for j in range(i + 1):
            matrix[i, j] = matrix[j, i] = values[k]
            k += 1
    out: FloatArray = matrix * _COV_SCALE
    return out


def _matrix_rows(matrix: FloatArray) -> list[list[float]]:
    km = np.asarray(matrix, dtype=np.float64) / _COV_SCALE
    return [[float(km[i, j]) for j in range(i + 1)] for i in range(6)]


def _check_covariance(matrix: FloatArray, what: str) -> FloatArray:
    m = np.array(matrix, dtype=np.float64)
    if (
        m.shape != (6, 6)
        or not np.all(np.isfinite(m))
        or not np.allclose(m, m.T, rtol=1e-12, atol=0)
    ):
        raise CcsdsError(f"{what} must be a finite symmetric 6x6 matrix")
    m.flags.writeable = False
    return m


def _g(value: float) -> str:
    """Format a value with up to 15 significant digits (reads back to the same printed value)."""
    return f"{value:.15g}"


# ---------------------------------------------------------------------------------------------
# OEM
# ---------------------------------------------------------------------------------------------
_OEM_META_KEYWORDS = (
    "OBJECT_NAME",
    "OBJECT_ID",
    "CENTER_NAME",
    "REF_FRAME",
    "REF_FRAME_EPOCH",
    "TIME_SYSTEM",
    "START_TIME",
    "USEABLE_START_TIME",
    "USEABLE_STOP_TIME",
    "STOP_TIME",
    "INTERPOLATION",
    "INTERPOLATION_DEGREE",
)
_OEM_META_MANDATORY = (
    "OBJECT_NAME",
    "OBJECT_ID",
    "CENTER_NAME",
    "REF_FRAME",
    "TIME_SYSTEM",
    "START_TIME",
    "STOP_TIME",
)


@dataclass(frozen=True)
class OemMetadata:
    """Metadata of one OEM segment.

    Attributes:
        object_name: Spacecraft name.
        object_id: International designator or other identifier.
        center_name: Origin of the reference frame, for example ``"EARTH"``.
        ref_frame: CCSDS reference-frame name, for example ``"EME2000"``.
        time_system: Time system of all epochs in the segment.
        start_time: Start of the segment's time span.
        stop_time: End of the segment's time span.
        ref_frame_epoch: Epoch of the frame, if the frame needs one.
        useable_start_time: Start of the recommended interval.
        useable_stop_time: End of the recommended interval.
        interpolation: Recommended interpolation method, for example ``"HERMITE"``.
        interpolation_degree: Recommended interpolation degree.
        comments: Metadata comments.
    """

    object_name: str
    object_id: str
    center_name: str
    ref_frame: str
    time_system: TimeScale
    start_time: Epoch
    stop_time: Epoch
    ref_frame_epoch: Epoch | None = None
    useable_start_time: Epoch | None = None
    useable_stop_time: Epoch | None = None
    interpolation: str | None = None
    interpolation_degree: int | None = None
    comments: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class OemCovariance:
    """One covariance matrix of an OEM segment.

    Attributes:
        epoch: Epoch of the covariance.
        matrix: 6x6 position-velocity covariance [m^2, m^2/s, m^2/s^2].
        ref_frame: Frame of the covariance (``None``: the segment's frame).
        comments: Comments of this covariance.
    """

    epoch: Epoch
    matrix: FloatArray
    ref_frame: str | None = None
    comments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the matrix."""
        object.__setattr__(self, "matrix", _check_covariance(self.matrix, "OEM covariance"))


@dataclass(frozen=True, eq=False)
class OemSegment:
    """One OEM segment: metadata, ephemeris lines and optional covariances.

    Attributes:
        metadata: Segment metadata.
        epochs: Ephemeris epochs.
        pv: States ``(N, 6)`` in m and m/s, in ``metadata.ref_frame``.
        acceleration: Optional accelerations ``(N, 3)`` [m/s^2]; NaN on lines without them.
        covariances: Covariance matrices.
        data_comments: Comments of the ephemeris data.
    """

    metadata: OemMetadata
    epochs: EpochArray
    pv: FloatArray
    acceleration: FloatArray | None = None
    covariances: tuple[OemCovariance, ...] = ()
    data_comments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate shapes and the ordering of the epochs."""
        pv = np.array(self.pv, dtype=np.float64)
        if pv.ndim != 2 or pv.shape != (len(self.epochs), 6) or not np.all(np.isfinite(pv)):
            raise CcsdsError(
                "OEM segment states must be finite with shape (N, 6) matching the epochs"
            )
        if len(self.epochs) == 0:
            raise CcsdsError("an OEM segment needs at least one ephemeris line")
        if self.acceleration is not None:
            acc = np.array(self.acceleration, dtype=np.float64)
            if acc.shape != (len(self.epochs), 3) or np.any(np.isinf(acc)):
                raise CcsdsError(
                    "OEM segment accelerations must have shape (N, 3), NaN where absent"
                )
            acc.flags.writeable = False
            object.__setattr__(self, "acceleration", acc)
        pv.flags.writeable = False
        object.__setattr__(self, "pv", pv)

    def to_states(self) -> StateArray:
        """Return the ephemeris as a :class:`~ratakit.orbits.StateArray`.

        Raises:
            CcsdsError: If the centre is not the Earth or the frame is not supported.
        """
        if self.metadata.center_name.strip().upper() != "EARTH":
            raise CcsdsError(
                f"only Earth-centred segments convert to states, not {self.metadata.center_name!r}"
            )
        return StateArray(self.epochs, ccsds_frame(self.metadata.ref_frame), self.pv, EARTH.gm_m3s2)


@dataclass(frozen=True)
class Oem:
    """An Orbit Ephemeris Message.

    Attributes:
        header: Message header.
        segments: One or more segments.
    """

    header: OdmHeader
    segments: tuple[OemSegment, ...]

    def __post_init__(self) -> None:
        """Check that there is a segment and that all segments share one time system."""
        if not self.segments:
            raise CcsdsError("an OEM needs at least one segment")
        systems = {s.metadata.time_system for s in self.segments}
        if len(systems) > 1:
            names = ", ".join(sorted(s.value for s in systems))
            raise CcsdsError(f"all OEM segments must use the same TIME_SYSTEM, got {names}")

    @classmethod
    def from_states(
        cls,
        states: StateArray,
        object_name: str,
        object_id: str,
        originator: str,
        *,
        time_system: TimeScale = TimeScale.UTC,
        ref_frame: str | None = None,
        creation_date: Epoch | None = None,
        interpolation: str | None = None,
        interpolation_degree: int | None = None,
    ) -> Oem:
        """Build a one-segment, Earth-centred OEM from a state array.

        Args:
            states: The ephemeris; ``START_TIME`` and ``STOP_TIME`` are its first and last epochs.
            object_name: ``OBJECT_NAME``.
            object_id: ``OBJECT_ID``.
            originator: ``ORIGINATOR``.
            time_system: Time system of the written epochs.
            ref_frame: CCSDS frame name (default: derived from the states' frame; required for
                ITRF to name the realization).
            creation_date: ``CREATION_DATE`` (default: now).
            interpolation: Optional ``INTERPOLATION``.
            interpolation_degree: Optional ``INTERPOLATION_DEGREE``.
        """
        meta = OemMetadata(
            object_name,
            object_id,
            "EARTH",
            _frame_name(states.frame, ref_frame),
            time_system,
            states.epochs[0],
            states.epochs[len(states) - 1],
            interpolation=interpolation,
            interpolation_degree=interpolation_degree,
        )
        segment = OemSegment(meta, states.epochs, states.pv)
        return cls(_new_header(originator, creation_date), (segment,))


def read_oem(text: str) -> Oem:
    """Parse an OEM in KVN format.

    Raises:
        CcsdsError: For malformed content; the message gives the line number and, for missing
            data, the mandatory keyword.
    """
    kind = "OEM"
    lines = list(_lines(text, kind))
    last_line = lines[-1].number if lines else 1
    version = _read_version(lines[0] if lines else None, kind)
    i = 1
    header = _header_block(kind)
    while i < len(lines) and lines[i].keyword != "META_START":
        header.add(lines[i])
        i += 1
    head = _finish_header(header, version, lines[i].number if i < len(lines) else last_line)
    segments: list[OemSegment] = []
    while i < len(lines):
        segment, i = _read_oem_segment(lines, i, last_line)
        segments.append(segment)
    if not segments:
        raise CcsdsError(f"OEM line {last_line}: the message has no META_START segment")
    first = segments[0].metadata.time_system
    for k, segment in enumerate(segments[1:], start=2):
        if segment.metadata.time_system is not first:
            raise CcsdsError(
                f"OEM segment {k}: TIME_SYSTEM {segment.metadata.time_system.value} differs from "
                f"{first.value} in segment 1; all segments must use the same time system"
            )
    return Oem(head, tuple(segments))


def _read_oem_segment(lines: list[_Line], i: int, last_line: int) -> tuple[OemSegment, int]:
    kind = "OEM"
    start_line = lines[i].number
    i += 1
    meta = _Block(kind, "metadata", _OEM_META_KEYWORDS)
    while i < len(lines) and lines[i].keyword != "META_STOP":
        if lines[i].keyword in ("META_START", "", "COVARIANCE_START"):
            raise CcsdsError(f"OEM line {lines[i].number}: META_STOP expected before this line")
        meta.add(lines[i])
        i += 1
    if i >= len(lines):
        raise CcsdsError(f"OEM line {last_line}: META_START at line {start_line} has no META_STOP")
    meta.require(_OEM_META_MANDATORY, lines[i].number)
    scale = _scale(meta.text("TIME_SYSTEM") or "", meta.values["TIME_SYSTEM"].number, kind)
    degree_line = meta.values.get("INTERPOLATION_DEGREE")
    degree = None
    if degree_line is not None:
        if not degree_line.value.isdigit():
            raise CcsdsError(
                f"OEM line {degree_line.number}: INTERPOLATION_DEGREE must be an integer"
            )
        degree = int(degree_line.value)
    start, stop = meta.epoch("START_TIME", scale), meta.epoch("STOP_TIME", scale)
    assert start is not None and stop is not None
    if stop < start:
        raise CcsdsError(
            f"OEM line {meta.values['STOP_TIME'].number}: STOP_TIME precedes START_TIME"
        )
    metadata = OemMetadata(
        meta.text("OBJECT_NAME") or "",
        meta.text("OBJECT_ID") or "",
        meta.text("CENTER_NAME") or "",
        meta.text("REF_FRAME") or "",
        scale,
        start,
        stop,
        meta.epoch("REF_FRAME_EPOCH", scale),
        meta.epoch("USEABLE_START_TIME", scale),
        meta.epoch("USEABLE_STOP_TIME", scale),
        meta.text("INTERPOLATION"),
        degree,
        tuple(meta.comments),
    )
    i += 1
    data_comments: list[str] = []
    epochs: list[Epoch] = []
    rows: list[list[float]] = []
    any_acceleration = False
    while i < len(lines) and lines[i].keyword not in ("META_START", "COVARIANCE_START"):
        line = lines[i]
        if line.keyword == "COMMENT":
            data_comments.append(line.value)
        elif line.keyword != "":
            raise CcsdsError(
                f"OEM line {line.number}: unexpected keyword {line.keyword} in ephemeris data"
            )
        else:
            parts = line.value.split()
            if len(parts) not in (7, 10):
                raise CcsdsError(
                    f"OEM line {line.number}: an ephemeris line needs an epoch and 6 values "
                    "(or 9 with accelerations)"
                )
            any_acceleration = any_acceleration or len(parts) == 10
            epoch = _parse_epoch(parts[0], scale, line.number, kind)
            if epoch < start or epoch > stop:
                raise CcsdsError(f"OEM line {line.number}: epoch is outside START_TIME..STOP_TIME")
            if epochs and epoch < epochs[-1]:
                raise CcsdsError(f"OEM line {line.number}: epochs must be in increasing order")
            try:
                values = [float(p) for p in parts[1:]]
            except ValueError:
                raise CcsdsError(
                    f"OEM line {line.number}: ephemeris values must be numbers"
                ) from None
            epochs.append(epoch)
            rows.append(values + [math.nan] * (9 - len(values)))
        i += 1
    if not epochs:
        raise CcsdsError(f"OEM line {lines[i - 1].number}: the segment has no ephemeris lines")
    data = np.array(rows) * _KM
    covariances: list[OemCovariance] = []
    if i < len(lines) and lines[i].keyword == "COVARIANCE_START":
        covariances, i = _read_oem_covariances(lines, i, scale, last_line)
    segment = OemSegment(
        metadata,
        EpochArray.from_epochs(epochs),
        data[:, :6],
        data[:, 6:9] if any_acceleration else None,
        tuple(covariances),
        tuple(data_comments),
    )
    return segment, i


def _read_oem_covariances(
    lines: list[_Line], i: int, scale: TimeScale, last_line: int
) -> tuple[list[OemCovariance], int]:
    start_line = lines[i].number
    i += 1
    out: list[OemCovariance] = []
    pending_comments: list[str] = []
    while i < len(lines) and lines[i].keyword != "COVARIANCE_STOP":
        line = lines[i]
        if line.keyword == "COMMENT":
            pending_comments.append(line.value)
            i += 1
            continue
        if line.keyword != "EPOCH":
            raise CcsdsError(f"OEM line {line.number}: covariance must start with EPOCH")
        epoch = _parse_epoch(line.value, scale, line.number, "OEM")
        i += 1
        frame = None
        if i < len(lines) and lines[i].keyword == "COV_REF_FRAME":
            frame = lines[i].value
            i += 1
        values: list[float] = []
        for row in range(6):
            if i >= len(lines) or lines[i].keyword != "":
                number = lines[i].number if i < len(lines) else last_line
                raise CcsdsError(f"OEM line {number}: covariance row {row + 1} of 6 expected")
            parts = lines[i].value.split()
            if len(parts) != row + 1:
                raise CcsdsError(
                    f"OEM line {lines[i].number}: covariance row {row + 1} needs {row + 1} values"
                )
            try:
                values += [float(p) for p in parts]
            except ValueError:
                raise CcsdsError(
                    f"OEM line {lines[i].number}: covariance values must be numbers"
                ) from None
            i += 1
        out.append(OemCovariance(epoch, _lower_to_matrix(values), frame, tuple(pending_comments)))
        pending_comments = []
    if i >= len(lines):
        raise CcsdsError(
            f"OEM line {last_line}: COVARIANCE_START at line {start_line} has no COVARIANCE_STOP"
        )
    return out, i + 1


def write_oem(
    oem: Oem,
    *,
    epoch_digits: int = 6,
    position_digits: int = 6,
    velocity_digits: int = 9,
    acceleration_digits: int = 12,
) -> str:
    """Format an OEM in KVN.

    Ephemeris values are written in fixed point with the given number of decimals in km, km/s
    and km/s^2 (defaults: 1 mm, 1 um/s, 1 nm/s^2); covariance values with 10 significant digits.
    Reading the text back gives exactly the printed values.

    Args:
        oem: The message.
        epoch_digits: Fractional-second digits of epochs.
        position_digits: Decimals of positions [km].
        velocity_digits: Decimals of velocities [km/s].
        acceleration_digits: Decimals of accelerations [km/s^2].
    """
    out = _write_header("OEM", oem.header)
    for segment in oem.segments:
        m = segment.metadata
        scale = m.time_system

        def ep(epoch: Epoch, s: TimeScale = scale) -> str:
            return _format_epoch(epoch, s, epoch_digits)

        out += ["", "META_START"]
        out += [f"COMMENT {c}" for c in m.comments]
        out += [
            f"OBJECT_NAME = {m.object_name}",
            f"OBJECT_ID = {m.object_id}",
            f"CENTER_NAME = {m.center_name}",
            f"REF_FRAME = {m.ref_frame}",
        ]
        if m.ref_frame_epoch is not None:
            out.append(f"REF_FRAME_EPOCH = {ep(m.ref_frame_epoch)}")
        out += [f"TIME_SYSTEM = {scale.value}", f"START_TIME = {ep(m.start_time)}"]
        if m.useable_start_time is not None:
            out.append(f"USEABLE_START_TIME = {ep(m.useable_start_time)}")
        if m.useable_stop_time is not None:
            out.append(f"USEABLE_STOP_TIME = {ep(m.useable_stop_time)}")
        out.append(f"STOP_TIME = {ep(m.stop_time)}")
        if m.interpolation is not None:
            out.append(f"INTERPOLATION = {m.interpolation}")
        if m.interpolation_degree is not None:
            out.append(f"INTERPOLATION_DEGREE = {m.interpolation_degree}")
        out += ["META_STOP", ""]
        out += [f"COMMENT {c}" for c in segment.data_comments]
        km = segment.pv / _KM
        acc = segment.acceleration / _KM if segment.acceleration is not None else None
        for k, epoch in enumerate(segment.epochs):
            fields = [ep(epoch)]
            fields += [f"{v:.{position_digits}f}" for v in km[k, :3]]
            fields += [f"{v:.{velocity_digits}f}" for v in km[k, 3:]]
            if acc is not None and not np.isnan(acc[k]).any():
                fields += [f"{v:.{acceleration_digits}f}" for v in acc[k]]
            out.append(" ".join(fields))
        if segment.covariances:
            out += ["", "COVARIANCE_START"]
            for cov in segment.covariances:
                out += [f"COMMENT {c}" for c in cov.comments]
                out.append(f"EPOCH = {ep(cov.epoch)}")
                if cov.ref_frame is not None:
                    out.append(f"COV_REF_FRAME = {cov.ref_frame}")
                out += [" ".join(f"{v:.10e}" for v in row) for row in _matrix_rows(cov.matrix)]
            out.append("COVARIANCE_STOP")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------
# OPM
# ---------------------------------------------------------------------------------------------
_OPM_META = (
    "OBJECT_NAME",
    "OBJECT_ID",
    "CENTER_NAME",
    "REF_FRAME",
    "REF_FRAME_EPOCH",
    "TIME_SYSTEM",
)
_OPM_META_MANDATORY = ("OBJECT_NAME", "OBJECT_ID", "CENTER_NAME", "REF_FRAME", "TIME_SYSTEM")
_OPM_STATE = ("EPOCH", "X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")
_OPM_KEPLER = (
    "SEMI_MAJOR_AXIS",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "TRUE_ANOMALY",
    "MEAN_ANOMALY",
    "GM",
)
_OPM_SPACECRAFT = ("MASS", "SOLAR_RAD_AREA", "SOLAR_RAD_COEFF", "DRAG_AREA", "DRAG_COEFF")
_COV_AXES = ("X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")
_OPM_COV_TERMS = tuple(
    (f"C{_COV_AXES[i]}_{_COV_AXES[j]}", i, j) for i in range(6) for j in range(i + 1)
)
_OPM_COV = ("COV_REF_FRAME", *(name for name, _, _ in _OPM_COV_TERMS))
_OPM_MAN = (
    "MAN_EPOCH_IGNITION",
    "MAN_DURATION",
    "MAN_DELTA_MASS",
    "MAN_REF_FRAME",
    "MAN_DV_1",
    "MAN_DV_2",
    "MAN_DV_3",
)
_SECTIONS = ("header", "metadata", "state vector", "Keplerian elements", "spacecraft parameters",
             "covariance", "maneuver", "user-defined parameters")  # fmt: skip


def _cov_unit(i: int, j: int) -> str:
    velocity_terms = (i >= 3) + (j >= 3)
    return ("km**2", "km**2/s", "km**2/s**2")[velocity_terms]


def _opm_section(keyword: str) -> int:
    if keyword in _HEADER_KEYWORDS:
        return 0
    if keyword in _OPM_META:
        return 1
    if keyword in _OPM_STATE:
        return 2
    if keyword in _OPM_KEPLER:
        return 3
    if keyword in _OPM_SPACECRAFT:
        return 4
    if keyword in _OPM_COV:
        return 5
    if keyword in _OPM_MAN:
        return 6
    if keyword.startswith("USER_DEFINED_"):
        return 7
    return -1


@dataclass(frozen=True)
class OpmMetadata:
    """OPM metadata (see :class:`OemMetadata` for the field meanings)."""

    object_name: str
    object_id: str
    center_name: str
    ref_frame: str
    time_system: TimeScale
    ref_frame_epoch: Epoch | None = None
    comments: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpmKeplerian:
    """Osculating Keplerian elements of an OPM.

    Attributes:
        a_m: Semi-major axis [m].
        e: Eccentricity.
        i_rad: Inclination [rad].
        raan_rad: Right ascension of the ascending node [rad].
        argp_rad: Argument of pericentre [rad].
        anomaly_rad: True or mean anomaly [rad].
        anomaly_type: ``AnomalyType.TRUE`` or ``AnomalyType.MEAN``.
        gm_m3s2: Gravitational parameter [m^3/s^2].
        comments: Comments of the block.
    """

    a_m: float
    e: float
    i_rad: float
    raan_rad: float
    argp_rad: float
    anomaly_rad: float
    anomaly_type: AnomalyType
    gm_m3s2: float
    comments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Only true and mean anomalies exist in an OPM."""
        if self.anomaly_type not in (AnomalyType.TRUE, AnomalyType.MEAN):
            raise CcsdsError("OPM Keplerian elements use a true or a mean anomaly")


@dataclass(frozen=True)
class OpmSpacecraft:
    """Spacecraft parameters of an OPM (each optional)."""

    mass_kg: float | None = None
    solar_rad_area_m2: float | None = None
    solar_rad_coeff: float | None = None
    drag_area_m2: float | None = None
    drag_coeff: float | None = None
    comments: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class OpmCovariance:
    """Position-velocity covariance of an OPM [m^2, m^2/s, m^2/s^2]."""

    matrix: FloatArray
    ref_frame: str | None = None
    comments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the matrix."""
        object.__setattr__(self, "matrix", _check_covariance(self.matrix, "OPM covariance"))


@dataclass(frozen=True, eq=False)
class OpmManeuver:
    """A planned maneuver of an OPM.

    Attributes:
        epoch_ignition: Ignition epoch.
        duration_s: Duration [s] (0 for an impulsive maneuver).
        delta_mass_kg: Mass change [kg] (negative or zero).
        ref_frame: Frame of the velocity change, for example ``"RTN"``.
        dv_mps: Velocity change ``(3,)`` [m/s].
        comments: Comments of the maneuver.
    """

    epoch_ignition: Epoch
    duration_s: float
    delta_mass_kg: float
    ref_frame: str
    dv_mps: FloatArray
    comments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the velocity change."""
        dv = np.array(self.dv_mps, dtype=np.float64)
        if dv.shape != (3,) or not np.all(np.isfinite(dv)):
            raise CcsdsError("maneuver velocity change must be 3 finite numbers")
        dv.flags.writeable = False
        object.__setattr__(self, "dv_mps", dv)


@dataclass(frozen=True, eq=False)
class Opm:
    """An Orbit Parameter Message.

    Attributes:
        header: Message header.
        metadata: Metadata.
        epoch: Epoch of the state vector.
        pv: State vector ``(6,)`` in m and m/s, in ``metadata.ref_frame``.
        state_comments: Comments of the state-vector block.
        keplerian: Optional osculating elements.
        spacecraft: Optional spacecraft parameters.
        covariance: Optional covariance.
        maneuvers: Planned maneuvers.
        user_defined: ``USER_DEFINED_*`` parameters (keyword without the prefix to value).
    """

    header: OdmHeader
    metadata: OpmMetadata
    epoch: Epoch
    pv: FloatArray
    state_comments: tuple[str, ...] = ()
    keplerian: OpmKeplerian | None = None
    spacecraft: OpmSpacecraft | None = None
    covariance: OpmCovariance | None = None
    maneuvers: tuple[OpmManeuver, ...] = ()
    user_defined: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the state vector."""
        pv = np.array(self.pv, dtype=np.float64)
        if pv.shape != (6,) or not np.all(np.isfinite(pv)):
            raise CcsdsError("OPM state vector must be 6 finite numbers")
        pv.flags.writeable = False
        object.__setattr__(self, "pv", pv)

    @classmethod
    def from_state(
        cls,
        state: State,
        object_name: str,
        object_id: str,
        originator: str,
        *,
        time_system: TimeScale = TimeScale.UTC,
        ref_frame: str | None = None,
        creation_date: Epoch | None = None,
        spacecraft: OpmSpacecraft | None = None,
    ) -> Opm:
        """Build an Earth-centred OPM from a state (see :meth:`Oem.from_states` for arguments)."""
        meta = OpmMetadata(
            object_name, object_id, "EARTH", _frame_name(state.frame, ref_frame), time_system
        )
        header = _new_header(originator, creation_date)
        return cls(header, meta, state.epoch, state.pv, spacecraft=spacecraft)

    def to_state(self) -> State:
        """Return the state vector as a :class:`~ratakit.orbits.State`.

        The gravitational parameter is the OPM's ``GM`` when Keplerian elements are present,
        otherwise the Earth's.

        Raises:
            CcsdsError: If the centre is not the Earth or the frame is not supported.
        """
        if self.metadata.center_name.strip().upper() != "EARTH":
            raise CcsdsError(
                f"only Earth-centred messages convert to states, not {self.metadata.center_name!r}"
            )
        gm = self.keplerian.gm_m3s2 if self.keplerian is not None else EARTH.gm_m3s2
        return State(self.epoch, ccsds_frame(self.metadata.ref_frame), self.pv, gm)


def read_opm(text: str) -> Opm:
    """Parse an OPM in KVN format.

    Raises:
        CcsdsError: For malformed content; the message gives the line number and, for missing
            data, the mandatory keyword.
    """
    kind = "OPM"
    lines = list(_lines(text, kind))
    last_line = lines[-1].number if lines else 1
    version = _read_version(lines[0] if lines else None, kind)
    blocks = [
        _header_block(kind),
        _Block(kind, "metadata", _OPM_META),
        _Block(kind, "state vector", _OPM_STATE),
        _Block(kind, "Keplerian elements", _OPM_KEPLER),
        _Block(kind, "spacecraft parameters", _OPM_SPACECRAFT),
        _Block(kind, "covariance", _OPM_COV),
    ]
    maneuvers: list[_Block] = []
    user: dict[str, str] = {}
    started = [False] * 8
    current = 0
    pending: list[str] = []
    last_block: _Block = blocks[0]

    def close(section: int, end: int) -> None:
        # Mandatory sections are always checked; optional ones only when present.
        if section <= 2 or started[section]:
            _close_section(section, blocks, maneuvers, end)

    for line in lines[1:]:
        if line.keyword in ("META_START", "META_STOP", "COVARIANCE_START", "COVARIANCE_STOP"):
            raise CcsdsError(f"OPM line {line.number}: {line.keyword} is not valid in an OPM")
        if line.keyword == "COMMENT":
            pending.append(line.value)
            continue
        section = _opm_section(line.keyword)
        if section < 0:
            raise CcsdsError(f"OPM line {line.number}: unknown keyword {line.keyword}")
        if section < current:
            raise CcsdsError(
                f"OPM line {line.number}: {line.keyword} belongs to the {_SECTIONS[section]}, "
                f"which must come before the {_SECTIONS[current]}"
            )
        for passed in range(current, section):
            close(passed, line.number)
        current = section
        started[section] = True
        if section == 7:
            key = line.keyword[len("USER_DEFINED_") :]
            if key in user:
                raise CcsdsError(f"OPM line {line.number}: duplicate keyword {line.keyword}")
            user[key] = line.value
            continue
        if section == 6:
            if line.keyword == "MAN_EPOCH_IGNITION":
                if maneuvers:
                    _close_section(6, blocks, maneuvers, line.number)
                maneuvers.append(_Block(kind, f"maneuver {len(maneuvers) + 1}", _OPM_MAN))
            elif not maneuvers:
                raise CcsdsError(
                    f"OPM line {line.number}: a maneuver must start with MAN_EPOCH_IGNITION"
                )
            block = maneuvers[-1]
        else:
            block = blocks[section]
        block.comments.extend(pending)
        pending = []
        block.add(line)
        last_block = block
    last_block.comments.extend(pending)
    for remaining in range(current, 8):
        close(remaining, last_line)

    header = _finish_header(blocks[0], version, last_line)
    meta = blocks[1]
    scale = _scale(meta.text("TIME_SYSTEM") or "", meta.values["TIME_SYSTEM"].number, kind)
    metadata = OpmMetadata(
        meta.text("OBJECT_NAME") or "",
        meta.text("OBJECT_ID") or "",
        meta.text("CENTER_NAME") or "",
        meta.text("REF_FRAME") or "",
        scale,
        meta.epoch("REF_FRAME_EPOCH", scale),
        tuple(meta.comments),
    )
    sv = blocks[2]
    epoch = sv.epoch("EPOCH", scale)
    assert epoch is not None
    values = [sv.number(k, "km") for k in ("X", "Y", "Z")]
    values += [sv.number(k, "km/s") for k in ("X_DOT", "Y_DOT", "Z_DOT")]
    pv = np.array([v for v in values if v is not None])
    return Opm(
        header,
        metadata,
        epoch,
        pv * _KM,
        tuple(sv.comments),
        _opm_keplerian(blocks[3]) if started[3] else None,
        _opm_spacecraft(blocks[4]) if started[4] else None,
        _opm_covariance(blocks[5]) if started[5] else None,
        tuple(_opm_maneuver(b, scale) for b in maneuvers),
        user,
    )


def _close_section(section: int, blocks: list[_Block], maneuvers: list[_Block], end: int) -> None:
    """Check the mandatory keywords of a section that has ended at line ``end``."""
    if section == 0:
        blocks[0].require(("CREATION_DATE", "ORIGINATOR"), end)
    elif section == 1:
        blocks[1].require(_OPM_META_MANDATORY, end)
    elif section == 2:
        blocks[2].require(_OPM_STATE, end)
    elif section == 3:
        block = blocks[3]
        block.require(_OPM_KEPLER[:5] + ("GM",), end)
        has_true, has_mean = "TRUE_ANOMALY" in block.values, "MEAN_ANOMALY" in block.values
        if has_true == has_mean:
            raise CcsdsError(
                f"OPM line {end}: Keplerian elements need exactly one of TRUE_ANOMALY and "
                "MEAN_ANOMALY"
            )
    elif section == 5:
        blocks[5].require(tuple(name for name, _, _ in _OPM_COV_TERMS), end)
    elif section == 6 and maneuvers:
        maneuvers[-1].require(_OPM_MAN, end)


def _opm_keplerian(block: _Block) -> OpmKeplerian:
    def num(keyword: str, unit: str | None) -> float:
        value = block.number(keyword, unit)
        assert value is not None
        return value

    true_anomaly = "TRUE_ANOMALY" in block.values
    anomaly = num("TRUE_ANOMALY" if true_anomaly else "MEAN_ANOMALY", "deg")
    return OpmKeplerian(
        num("SEMI_MAJOR_AXIS", "km") * _KM,
        num("ECCENTRICITY", None),
        math.radians(num("INCLINATION", "deg")),
        math.radians(num("RA_OF_ASC_NODE", "deg")),
        math.radians(num("ARG_OF_PERICENTER", "deg")),
        math.radians(anomaly),
        AnomalyType.TRUE if true_anomaly else AnomalyType.MEAN,
        num("GM", "km**3/s**2") * _KM**3,
        tuple(block.comments),
    )


def _opm_spacecraft(block: _Block) -> OpmSpacecraft:
    return OpmSpacecraft(
        block.number("MASS", "kg"),
        block.number("SOLAR_RAD_AREA", "m**2"),
        block.number("SOLAR_RAD_COEFF", None),
        block.number("DRAG_AREA", "m**2"),
        block.number("DRAG_COEFF", None),
        tuple(block.comments),
    )


def _opm_covariance(block: _Block) -> OpmCovariance:
    values = []
    for name, i, j in _OPM_COV_TERMS:
        value = block.number(name, _cov_unit(i, j))
        assert value is not None
        values.append(value)
    return OpmCovariance(
        _lower_to_matrix(values), block.text("COV_REF_FRAME"), tuple(block.comments)
    )


def _opm_maneuver(block: _Block, scale: TimeScale) -> OpmManeuver:
    def num(keyword: str, unit: str) -> float:
        value = block.number(keyword, unit)
        assert value is not None
        return value

    epoch = block.epoch("MAN_EPOCH_IGNITION", scale)
    assert epoch is not None
    dv = np.array([num(f"MAN_DV_{k}", "km/s") for k in (1, 2, 3)]) * _KM
    return OpmManeuver(
        epoch,
        num("MAN_DURATION", "s"),
        num("MAN_DELTA_MASS", "kg"),
        block.text("MAN_REF_FRAME") or "",
        dv,
        tuple(block.comments),
    )


def write_opm(opm: Opm, *, epoch_digits: int = 6) -> str:
    """Format an OPM in KVN.

    Numbers are written with up to 15 significant digits in CCSDS units, with the units in
    brackets. Reading the text back gives exactly the printed values.
    """
    m = opm.metadata
    scale = m.time_system

    def ep(epoch: Epoch) -> str:
        return _format_epoch(epoch, scale, epoch_digits)

    def comments(items: Sequence[str]) -> list[str]:
        return [f"COMMENT {c}" for c in items]

    out = _write_header("OPM", opm.header)
    out += [""] + comments(m.comments)
    out += [
        f"OBJECT_NAME = {m.object_name}",
        f"OBJECT_ID = {m.object_id}",
        f"CENTER_NAME = {m.center_name}",
        f"REF_FRAME = {m.ref_frame}",
    ]
    if m.ref_frame_epoch is not None:
        out.append(f"REF_FRAME_EPOCH = {ep(m.ref_frame_epoch)}")
    out.append(f"TIME_SYSTEM = {scale.value}")
    out += [""] + comments(opm.state_comments) + [f"EPOCH = {ep(opm.epoch)}"]
    km = opm.pv / _KM
    for name, value in zip(("X", "Y", "Z"), km[:3], strict=True):
        out.append(f"{name} = {_g(value)} [km]")
    for name, value in zip(("X_DOT", "Y_DOT", "Z_DOT"), km[3:], strict=True):
        out.append(f"{name} = {_g(value)} [km/s]")
    k = opm.keplerian
    if k is not None:
        anomaly = "TRUE_ANOMALY" if k.anomaly_type is AnomalyType.TRUE else "MEAN_ANOMALY"
        out += [""] + comments(k.comments)
        out += [
            f"SEMI_MAJOR_AXIS = {_g(k.a_m / _KM)} [km]",
            f"ECCENTRICITY = {_g(k.e)}",
            f"INCLINATION = {_g(math.degrees(k.i_rad))} [deg]",
            f"RA_OF_ASC_NODE = {_g(math.degrees(k.raan_rad))} [deg]",
            f"ARG_OF_PERICENTER = {_g(math.degrees(k.argp_rad))} [deg]",
            f"{anomaly} = {_g(math.degrees(k.anomaly_rad))} [deg]",
            f"GM = {_g(k.gm_m3s2 / _KM**3)} [km**3/s**2]",
        ]
    s = opm.spacecraft
    if s is not None:
        out += [""] + comments(s.comments)
        for name, value, unit in (
            ("MASS", s.mass_kg, " [kg]"),
            ("SOLAR_RAD_AREA", s.solar_rad_area_m2, " [m**2]"),
            ("SOLAR_RAD_COEFF", s.solar_rad_coeff, ""),
            ("DRAG_AREA", s.drag_area_m2, " [m**2]"),
            ("DRAG_COEFF", s.drag_coeff, ""),
        ):
            if value is not None:
                out.append(f"{name} = {_g(value)}{unit}")
    c = opm.covariance
    if c is not None:
        out += [""] + comments(c.comments)
        if c.ref_frame is not None:
            out.append(f"COV_REF_FRAME = {c.ref_frame}")
        rows = _matrix_rows(c.matrix)
        for name, i, j in _OPM_COV_TERMS:
            out.append(f"{name} = {rows[i][j]:.10e} [{_cov_unit(i, j)}]")
    for man in opm.maneuvers:
        dv = man.dv_mps / _KM
        out += [""] + comments(man.comments)
        out += [
            f"MAN_EPOCH_IGNITION = {ep(man.epoch_ignition)}",
            f"MAN_DURATION = {_g(man.duration_s)} [s]",
            f"MAN_DELTA_MASS = {_g(man.delta_mass_kg)} [kg]",
            f"MAN_REF_FRAME = {man.ref_frame}",
        ]
        out += [f"MAN_DV_{i + 1} = {_g(v)} [km/s]" for i, v in enumerate(dv)]
    if opm.user_defined:
        out.append("")
        out += [f"USER_DEFINED_{key} = {value}" for key, value in opm.user_defined.items()]
    return "\n".join(out) + "\n"
