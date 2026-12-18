"""Validation of time scales against IERS Bulletin C, SOFA test values and ERFA."""

from collections.abc import Callable

import numpy as np
import pytest

from ratakit import Epoch, TimeError, TimeScale
from ratakit._impl import timescales as ts

UTC, TAI, TT = TimeScale.UTC, TimeScale.TAI, TimeScale.TT

# IERS Bulletin C: (UTC date, TAI-UTC in seconds from that date). Independent copy of the table.
BULLETIN_C = [
    ((1972, 1, 1), 10),
    ((1972, 7, 1), 11),
    ((1973, 1, 1), 12),
    ((1974, 1, 1), 13),
    ((1975, 1, 1), 14),
    ((1976, 1, 1), 15),
    ((1977, 1, 1), 16),
    ((1978, 1, 1), 17),
    ((1979, 1, 1), 18),
    ((1980, 1, 1), 19),
    ((1981, 7, 1), 20),
    ((1982, 7, 1), 21),
    ((1983, 7, 1), 22),
    ((1985, 7, 1), 23),
    ((1988, 1, 1), 24),
    ((1990, 1, 1), 25),
    ((1991, 1, 1), 26),
    ((1992, 7, 1), 27),
    ((1993, 7, 1), 28),
    ((1994, 7, 1), 29),
    ((1996, 1, 1), 30),
    ((1997, 7, 1), 31),
    ((1999, 1, 1), 32),
    ((2006, 1, 1), 33),
    ((2009, 1, 1), 34),
    ((2012, 7, 1), 35),
    ((2015, 7, 1), 36),
    ((2017, 1, 1), 37),
]


def _prev_day(date: tuple[int, int, int]) -> str:
    civil = int(ts.days_from_civil(*date)) - 1
    y, m, d = (int(v) for v in ts.civil_from_days(civil))
    return f"{y:04d}-{m:02d}-{d:02d}"


@pytest.mark.parametrize(("date", "offset"), BULLETIN_C)
def test_tai_minus_utc_matches_bulletin_c_exactly(
    date: tuple[int, int, int], offset: int, record_validation: Callable[..., None]
) -> None:
    y, m, d = date
    utc = Epoch.from_calendar(y, m, d, scale=UTC)
    same_label_tai = Epoch.from_calendar(y, m, d, scale=TAI)
    error = abs((utc - same_label_tai).total_seconds() - offset)
    record_validation(
        "Time scales", "TAI-UTC at each leap-second step", "IERS Bulletin C",
        "28 steps, 1972-2017", 0.0, error, "s",
    )  # fmt: skip
    assert error == 0.0


@pytest.mark.parametrize(("date", "offset"), BULLETIN_C[1:])
def test_every_leap_second_is_inserted_at_the_step(date: tuple[int, int, int], offset: int) -> None:
    utc = Epoch.from_calendar(*date, scale=UTC)
    prev = dict(BULLETIN_C)[date] - 1
    prev_day = _prev_day(date)
    leap = Epoch.from_iso(prev_day + "T23:59:60")
    last = Epoch.from_iso(prev_day + "T23:59:59")
    assert (utc - leap).total_seconds() == 1.0
    assert (leap - last).total_seconds() == 1.0
    # 23:59:60 carries the previous offset: its TAI label is 86400 s + prev after midnight.
    tai_midnight = Epoch.from_iso(prev_day + "T00:00:00", TAI)
    assert (leap - tai_midnight).total_seconds() == 86400.0 + prev


def test_sofa_utctai_and_taitt(record_validation: Callable[..., None]) -> None:
    # SOFA t_sofa_c: iauUtctai(2453750.5, 0.892100694) -> tai2 = 0.892482639 and
    # iauTaitt(2453750.5, 0.892482639) -> tt2 = 0.892855139 (2006-01-15T21:24:37.5 UTC).
    utc = Epoch.from_iso("2006-01-15T21:24:37.5")
    assert utc.jd(UTC) == pytest.approx(2453750.5 + 0.892100694, abs=1e-9)
    assert utc.jd(TAI) == pytest.approx(2453750.5 + 0.892482639, abs=1e-9)
    assert utc.jd(TT) == pytest.approx(2453750.5 + 0.892855139, abs=1e-9)
    worst = max(
        abs(utc.jd(UTC) - (2453750.5 + 0.892100694)),
        abs(utc.jd(TAI) - (2453750.5 + 0.892482639)),
        abs(utc.jd(TT) - (2453750.5 + 0.892855139)),
    )
    record_validation(
        "Time scales", "UTC to TAI to TT", "SOFA test values (iauUtctai, iauTaitt)",
        "2006-01-15T21:24:37.5 UTC, values printed to 1e-9 day", 86400e-9, worst * 86400.0, "s",
    )  # fmt: skip


def test_sofa_dtdb_reference_within_10_microseconds(record_validation: Callable[..., None]) -> None:
    # SOFA t_sofa_c iauDtdb(2448939.5, 0.123, 0.76543, 5.0123, 5525.242, 3190.0)
    # = -0.1280368005936998991e-2 s. The reference includes a topocentric term of at most
    # ~2 microseconds that the geocentric series omits.
    d = 2448939.5 + 0.123 - 2451545.0
    days = np.floor(d)
    secs = (d - days) * 86400.0
    error = abs(float(ts.tdb_minus_tt(days, secs)) + 0.1280368005936999e-2)
    record_validation(
        "Time scales", "TDB-TT", "SOFA test value (iauDtdb, topocentric)",
        "1992-11-13, geocentric series", 10e-6, error, "s",
    )  # fmt: skip
    assert error < 10e-6


def test_tdb_agrees_with_erfa_within_10_microseconds_1972_2050(
    record_validation: Callable[..., None],
) -> None:
    erfa = pytest.importorskip("erfa")
    jd = np.linspace(2441317.5, 2470000.0, 50000)
    ref = erfa.dtdb(jd, 0.0, 0.0, 0.0, 0.0, 0.0)
    d = jd - 2451545.0
    days = np.floor(d)
    mine = ts.tdb_minus_tt(days, (d - days) * 86400.0)
    error = float(np.max(np.abs(mine - ref)))
    record_validation(
        "Time scales", "TDB-TT", "ERFA dtdb (geocentric)", "50,000 epochs, 1972-2050",
        10e-6, error, "s",
    )  # fmt: skip
    assert error < 10e-6


def test_utc_to_tai_agrees_with_erfa_across_all_leap_second_eras(
    record_validation: Callable[..., None],
) -> None:
    erfa = pytest.importorskip("erfa")
    rng = np.random.default_rng(1)
    for day_offset, frac in zip(
        rng.integers(0, 54 * 365, 500), rng.uniform(0.0, 0.999, 500), strict=True
    ):
        civil = int(ts.days_from_civil(1972, 1, 1)) + int(day_offset)
        y, m, d = (int(v) for v in ts.civil_from_days(civil))
        sod = frac * 86400.0
        e = Epoch.from_calendar(y, m, d, int(sod // 3600), int(sod % 3600 // 60), sod % 60)
        hh, mm, ss = int(sod // 3600), int(sod % 3600 // 60), sod % 60
        # dtf2d handles ERFA's quasi-JD convention on leap-second days.
        utc1, utc2 = erfa.dtf2d("UTC", y, m, d, hh, mm, ss)
        tai1, tai2 = erfa.utctai(utc1, utc2)
        # float64 Julian dates resolve only ~4e-5 s, hence the 1e-9 day tolerance.
        error = abs(e.jd(TAI) - (tai1 + tai2))
        record_validation(
            "Time scales", "UTC to TAI", "ERFA utctai", "500 random UTC times, 1972-2025",
            86400e-9, error * 86400.0, "s",
        )  # fmt: skip
        assert error < 1e-9


def test_leap_second_instants_are_distinct_and_ordered() -> None:
    labels = ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"]
    epochs = [Epoch.from_iso(s) for s in labels]
    assert epochs[0] < epochs[1] < epochs[2]
    assert [e.to_iso(digits=0) for e in epochs] == [s + "Z" for s in labels]


def test_utc_extrapolation_guard_at_table_expiry() -> None:
    with pytest.raises(TimeError):
        Epoch.from_iso("2027-06-28")
    assert Epoch.from_iso("2027-06-27").to_iso(digits=0) == "2027-06-27T00:00:00Z"
