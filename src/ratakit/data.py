"""Bundled and updatable IERS data: leap seconds and Earth orientation parameters.

Ratakit ships a snapshot of IERS ``finals2000A`` and ``Leap_Second.dat`` so it works offline.
:func:`update` downloads current files into the user cache directory, and later sessions use
them automatically.
"""

from __future__ import annotations

import gzip
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import platformdirs
from numpy.typing import ArrayLike

from ratakit._impl.eop import EopTable, EopValues, parse_finals2000a, parse_leap_second_dat
from ratakit._impl.timescales import LeapSecondTable
from ratakit.errors import DataError

__all__ = [
    "DataContext",
    "cache_dir",
    "get_data_context",
    "set_data_context",
    "update",
]

EOP_URL = "https://datacenter.iers.org/data/9/finals2000A.all"
LEAP_URL = "https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat"
EOP_FILENAME = "finals2000A.all"
LEAP_FILENAME = "Leap_Second.dat"
_BUNDLED_EOP = "finals2000A.txt.gz"


@dataclass(frozen=True, eq=False)
class DataContext:
    """Leap-second table and EOP table used by time-scale and frame conversions."""

    leap_seconds: LeapSecondTable
    eop: EopTable

    @classmethod
    def bundled(cls) -> DataContext:
        """Load the snapshot shipped with this release (no network access)."""
        try:
            files = resources.files("ratakit._data")
            leap_text = files.joinpath(LEAP_FILENAME).read_text(encoding="utf-8")
            eop_text = gzip.decompress(files.joinpath(_BUNDLED_EOP).read_bytes()).decode("ascii")
        except (OSError, UnicodeDecodeError, ModuleNotFoundError) as exc:
            raise DataError(f"cannot read bundled data: {exc}") from exc
        return cls(parse_leap_second_dat(leap_text), parse_finals2000a(eop_text))

    @classmethod
    def from_files(
        cls, eop_path: str | os.PathLike[str], leap_path: str | os.PathLike[str]
    ) -> DataContext:
        """Load a finals2000A file and a ``Leap_Second.dat`` file.

        Raises:
            DataError: If a file cannot be read or parsed.
        """
        try:
            eop_text = Path(eop_path).read_text(encoding="ascii")
            leap_text = Path(leap_path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise DataError(f"cannot read data file: {exc}") from exc
        return cls(parse_leap_second_dat(leap_text), parse_finals2000a(eop_text))

    @classmethod
    def default(cls) -> DataContext:
        """Return the cached files from :func:`update` if both exist, else the bundled data."""
        eop_path = cache_dir() / EOP_FILENAME
        leap_path = cache_dir() / LEAP_FILENAME
        if eop_path.is_file() and leap_path.is_file():
            return cls.from_files(eop_path, leap_path)
        return cls.bundled()

    def eop_at(self, mjd_utc: ArrayLike, points: int = 4) -> EopValues:
        """Interpolate EOP at UTC Modified Julian Dates (see :meth:`EopTable.interpolate`)."""
        return self.eop.interpolate(mjd_utc, self.leap_seconds, points)


_context: DataContext | None = None


def cache_dir() -> Path:
    """Return the user cache directory where :func:`update` stores downloaded files."""
    return Path(platformdirs.user_cache_dir("ratakit"))


def get_data_context() -> DataContext:
    """Return the active DataContext, loading :meth:`DataContext.default` on first use."""
    global _context
    if _context is None:
        _context = DataContext.default()
    return _context


def set_data_context(context: DataContext | None) -> None:
    """Set the active DataContext. Pass ``None`` to reload the default on next use."""
    global _context
    _context = context


def _download(url: str, timeout_s: float) -> bytes:
    """Fetch ``url`` over HTTPS and return the body."""
    if not url.startswith("https://"):
        raise DataError(f"refusing non-HTTPS URL {url}")
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
            body: bytes = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DataError(f"download of {url} failed: {exc}") from exc
    return body


def _write_atomic(path: Path, content: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def update(timeout_s: float = 30.0) -> DataContext:
    """Download current IERS files into the user cache and make them the active context.

    Both files are downloaded and parsed before anything is written, so a failed or
    corrupt download leaves the existing data untouched.

    Args:
        timeout_s: Network timeout per file in seconds.

    Returns:
        The new active DataContext.

    Raises:
        DataError: If a download fails or a file cannot be parsed.
    """
    eop_bytes = _download(EOP_URL, timeout_s)
    leap_bytes = _download(LEAP_URL, timeout_s)
    try:
        context = DataContext(
            parse_leap_second_dat(leap_bytes.decode("utf-8")),
            parse_finals2000a(eop_bytes.decode("ascii")),
        )
    except UnicodeDecodeError as exc:
        raise DataError(f"downloaded file is not valid text: {exc}") from exc
    target = cache_dir()
    try:
        target.mkdir(parents=True, exist_ok=True)
        _write_atomic(target / LEAP_FILENAME, leap_bytes)
        _write_atomic(target / EOP_FILENAME, eop_bytes)
    except OSError as exc:
        raise DataError(f"cannot write to cache directory {target}: {exc}") from exc
    set_data_context(context)
    return context
