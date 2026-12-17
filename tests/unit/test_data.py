import gzip
import urllib.error
import urllib.request
import warnings
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from ratakit import DataContext, DataError, Epoch, RatakitWarning, TimeError, data
from ratakit._impl import timescales as ts
from ratakit._impl.eop import EopTable, parse_finals2000a, parse_leap_second_dat

FINALS_SAMPLE = (
    "73 1 2 41684.00 I  0.120733 0.009786  0.136966 0.015902  I 0.8084178 0.0002710  0.0000 0.1916"
    "  P    -0.766    0.199    -0.720    0.300\n"
    "73 1 3 41685.00 I  0.118980 0.011039  0.135656 0.013616  I 0.8056163 0.0002710  3.5563 0.1916"
    "  P    -0.751    0.199    -0.701    0.300\n"
    "28 2 4 61805.00\n"
    "271217 61756.00 P  0.093473 0.017871  0.294180 0.029950  P-0.2992836 0.0254096\n"
)

LEAP_SAMPLE = """\
#  File expires on 28 June 2027
    41317.0    1  1 1972       10
    41499.0    1  7 1972       11
"""


def _synthetic_table(n: int = 10) -> EopTable:
    mjd = 57750.0 + np.arange(n)
    zeros = np.zeros(n)
    return EopTable(mjd, mjd * 1e-3, zeros + 0.5, zeros, zeros, zeros, zeros, np.zeros(n, bool))


# ---- bundled data ---------------------------------------------------------------
def test_bundled_context_contents() -> None:
    ctx = DataContext.bundled()
    assert ctx.leap_seconds.offsets_s[-1] == 37
    assert ctx.leap_seconds.offsets_s.size == 28
    assert ctx.leap_seconds.expires_day == int(ts.days_from_civil(2027, 6, 28))
    eop = ctx.eop
    assert eop.first_mjd == 41684.0  # 1973-01-02
    assert eop.last_mjd > 61000.0
    assert np.all(np.diff(eop.mjd) == 1.0)
    assert eop.last_observed_mjd < eop.last_mjd
    assert eop.predicted[-1] and not eop.predicted[0]


def test_bundled_first_row_matches_published_values() -> None:
    eop = DataContext.bundled().eop
    assert (eop.xp_arcsec[0], eop.yp_arcsec[0], eop.ut1_minus_utc_s[0]) == (
        0.120733,
        0.136966,
        0.8084178,
    )
    assert (eop.lod_ms[0], eop.dx_mas[0], eop.dy_mas[0]) == (0.0, -0.766, -0.720)


def test_bundled_files_fit_the_size_budget() -> None:
    files = resources.files("ratakit._data")
    total = sum(len(f.read_bytes()) for f in files.iterdir() if f.is_file())
    assert total < 5_000_000


def test_default_is_bundled_without_cache() -> None:
    assert data.get_data_context().eop.first_mjd == 41684.0


# ---- parsers ----------------------------------------------------------------------
def test_parse_finals_sample_skips_date_only_rows() -> None:
    table = parse_finals2000a(FINALS_SAMPLE)
    assert table.mjd.tolist() == [41684.0, 41685.0, 61756.0]
    assert table.lod_ms[1] == 3.5563
    assert table.dx_mas[2] == 0.0 and table.dy_mas[2] == 0.0  # missing values stored as 0
    assert table.predicted.tolist() == [False, False, True]


def test_parse_finals_errors_name_the_line() -> None:
    with pytest.raises(DataError, match="line 2"):
        parse_finals2000a(FINALS_SAMPLE.splitlines()[0] + "\n73 1 3 4168x.00 I  0.118980\n")
    with pytest.raises(DataError):
        parse_finals2000a("")
    with pytest.raises(DataError, match="line 1"):
        parse_finals2000a("73 1 2 41684.00 I  0.120733 0.009786\n")


def test_parse_leap_second_dat() -> None:
    table = parse_leap_second_dat(LEAP_SAMPLE)
    assert table.offsets_s.tolist() == [10, 11]
    assert table.expires_day == int(ts.days_from_civil(2027, 6, 28))
    assert parse_leap_second_dat(LEAP_SAMPLE.replace("June", "Jun")).offsets_s.size == 2


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("    41317.0    1  1 1972       10\n", "expires"),
        ("#  File expires on 28 June 2027\n", "no leap-second rows"),
        ("#  File expires on 28 June 2027\n    41318.0    1  1 1972       10\n", "does not match"),
        ("#  File expires on 28 June 2027\nnot a row\n", "line 2"),
        ("#  File expires on 28 Smarch 2027\n    41317.0    1  1 1972       10\n", "month"),
        ("#  File expires on 28 June 1970\n    41317.0    1  1 1972       10\n", "invalid"),
    ],
)
def test_parse_leap_second_dat_errors(text: str, match: str) -> None:
    with pytest.raises(DataError, match=match):
        parse_leap_second_dat(text)


def test_eop_table_validation() -> None:
    z = np.zeros(3)
    with pytest.raises(DataError):
        EopTable(np.array([1.0, 2.0, 3.0]), z, z, z, z, z, np.zeros(2), np.zeros(3, bool))
    with pytest.raises(DataError):
        EopTable(np.array([1.0, 1.0, 3.0]), z, z, z, z, z, z, np.zeros(3, bool))
    with pytest.raises(DataError):
        EopTable(np.array([1.0]), z[:1], z[:1], z[:1], z[:1], z[:1], z[:1], np.zeros(1, bool))


# ---- interpolation ----------------------------------------------------------------
def test_interpolation_reproduces_nodes_and_cubics_exactly() -> None:
    leap = DataContext.bundled().leap_seconds
    mjd = 57750.0 + np.arange(12)
    x = 0.1 + 0.02 * (mjd - 57750) - 0.003 * (mjd - 57750) ** 2 + 1e-4 * (mjd - 57750) ** 3
    z = np.zeros(12)
    table = EopTable(mjd, x, z, z, z, z, z, np.zeros(12, bool))
    q = np.array([57750.0, 57753.37, 57755.5, 57760.99, 57761.0])
    expected = 0.1 + 0.02 * (q - 57750) - 0.003 * (q - 57750) ** 2 + 1e-4 * (q - 57750) ** 3
    got = table.interpolate(q, leap).xp_arcsec
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_interpolation_window_size_is_configurable() -> None:
    leap = DataContext.bundled().leap_seconds
    table = _synthetic_table()
    lin = table.interpolate(57752.25, leap, points=2).xp_arcsec
    assert lin[0] == pytest.approx(57752.25 * 1e-3)
    with pytest.raises(DataError):
        table.interpolate(57752.0, leap, points=1)
    with pytest.raises(DataError):
        table.interpolate(57752.0, leap, points=11)


def test_ut1_utc_is_continuous_through_a_leap_second() -> None:
    ctx = DataContext.bundled()
    # Leap second at the end of 2016-12-31 (MJD 57753 -> 57754): UT1-UTC steps by +1 s.
    before = ctx.eop_at(57753.9999).ut1_minus_utc_s[0]
    after = ctx.eop_at(57754.0001).ut1_minus_utc_s[0]
    assert after - before == pytest.approx(1.0, abs=2e-3)


def test_interpolation_beyond_data_warns_and_holds_last_row() -> None:
    ctx = DataContext.bundled()
    last = ctx.eop.last_mjd
    with pytest.warns(RatakitWarning, match="beyond"):
        vals = ctx.eop_at([last + 30.0, last])
    assert vals.xp_arcsec[0] == vals.xp_arcsec[1] == ctx.eop.xp_arcsec[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ctx.eop_at(last - 5.5)  # inside the data: no warning


def test_interpolation_before_data_or_nonfinite_raises() -> None:
    ctx = DataContext.bundled()
    with pytest.raises(DataError):
        ctx.eop_at(41000.0)
    with pytest.raises(DataError):
        ctx.eop_at(float("nan"))


def test_eop_query_before_leap_table_raises() -> None:
    tiny = ts.LeapSecondTable.from_entries([(2030, 1, 1, 40)], (2031, 1, 1))
    with pytest.raises(DataError):
        _synthetic_table().interpolate(57752.0, tiny)


# ---- context management -----------------------------------------------------------
def test_from_files_round_trip_and_errors(tmp_path: Path) -> None:
    eop = tmp_path / "finals2000A.all"
    leap = tmp_path / "Leap_Second.dat"
    eop.write_text(FINALS_SAMPLE)
    leap.write_text(LEAP_SAMPLE)
    ctx = DataContext.from_files(eop, leap)
    assert ctx.eop.mjd.shape == (3,)
    with pytest.raises(DataError):
        DataContext.from_files(tmp_path / "missing", leap)
    eop.write_bytes(b"\xff\xfe")
    with pytest.raises(DataError):
        DataContext.from_files(eop, leap)


def _bundled_payloads() -> tuple[bytes, bytes]:
    files = resources.files("ratakit._data")
    leap = files.joinpath("Leap_Second.dat").read_bytes()
    eop = gzip.decompress(files.joinpath("finals2000A.txt.gz").read_bytes())
    return eop, leap


def test_update_writes_cache_and_activates_context(monkeypatch: pytest.MonkeyPatch) -> None:
    eop, leap = _bundled_payloads()
    urls: list[str] = []

    def fake(url: str, timeout_s: float) -> bytes:
        urls.append(url)
        return eop if url == data.EOP_URL else leap

    monkeypatch.setattr(data, "_download", fake)
    ctx = data.update(timeout_s=5)
    assert urls == [data.EOP_URL, data.LEAP_URL]
    assert (data.cache_dir() / data.EOP_FILENAME).read_bytes() == eop
    assert data.get_data_context() is ctx
    data.set_data_context(None)
    again = data.get_data_context()  # now loaded from the cache
    assert again is not ctx
    assert again.eop.last_mjd == ctx.eop.last_mjd


def test_update_failure_leaves_cache_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    eop, leap = _bundled_payloads()
    monkeypatch.setattr(
        data, "_download", lambda url, t: b"garbage" if url == data.EOP_URL else leap
    )
    with pytest.raises(DataError):
        data.update()
    assert not data.cache_dir().exists()
    monkeypatch.setattr(data, "_download", lambda url, t: b"\xff\xfe")
    with pytest.raises(DataError, match="valid text"):
        data.update()
    assert not data.cache_dir().exists()


def test_update_reports_unwritable_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    eop, leap = _bundled_payloads()
    monkeypatch.setattr(data, "_download", lambda url, t: eop if url == data.EOP_URL else leap)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(data, "cache_dir", lambda: blocker / "sub")
    with pytest.raises(DataError, match="cache directory"):
        data.update()


def test_download_wraps_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(url: str, timeout: float) -> None:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(DataError, match="offline"):
        data._download("https://example.invalid/x", 1.0)
    with pytest.raises(DataError, match="HTTPS"):
        data._download("http://example.invalid/x", 1.0)


def test_download_returns_body(monkeypatch: pytest.MonkeyPatch) -> None:
    class Resp:
        def __enter__(self) -> "Resp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b"body"

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: Resp())
    assert data._download("https://example.invalid/x", 1.0) == b"body"


def test_time_conversions_use_the_active_context() -> None:
    with pytest.raises(TimeError, match="expiry"):
        Epoch.from_iso("2029-01-01")
    bundled = DataContext.bundled()
    longer = ts.LeapSecondTable.from_entries(
        [(1972, 1, 1, 10), (2017, 1, 1, 37)], expires=(2031, 1, 1)
    )
    data.set_data_context(DataContext(longer, bundled.eop))
    assert Epoch.from_iso("2029-01-01").to_iso(digits=0) == "2029-01-01T00:00:00Z"
