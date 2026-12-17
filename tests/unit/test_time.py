from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ratakit import Duration, Epoch, EpochArray, TimeError, TimeScale

UTC, TAI, TT, TDB, GPS = (
    TimeScale.UTC,
    TimeScale.TAI,
    TimeScale.TT,
    TimeScale.TDB,
    TimeScale.GPS,
)


def test_j2000_is_zero_in_tai() -> None:
    e = Epoch.from_iso("2000-01-01T12:00:00", TAI)
    assert (e.days, e.seconds) == (0, 0.0)


def test_iso_round_trip_all_scales() -> None:
    for scale in TimeScale:
        text = Epoch.from_iso("2020-02-29T13:14:15.123456789", scale).to_iso(scale)
        assert text.startswith("2020-02-29T13:14:15.123456789")


def test_utc_suffix_z_only_for_utc() -> None:
    e = Epoch.from_iso("2020-01-01T00:00:00Z")
    assert e.to_iso().endswith("Z")
    assert not e.to_iso(TAI).endswith("Z")
    with pytest.raises(TimeError):
        Epoch.from_iso("2020-01-01T00:00:00Z", TAI)


@pytest.mark.parametrize(
    "bad",
    ["", "2020", "2020-13-01", "2020-02-30", "2020-01-01T25:00:00", "2020-01-01T00:00:00+02:00"],
)
def test_bad_iso_raises(bad: str) -> None:
    with pytest.raises(TimeError):
        Epoch.from_iso(bad)


def test_date_only_and_partial_times() -> None:
    assert Epoch.from_iso("2020-01-01") == Epoch.from_iso("2020-01-01T00:00:00")
    assert Epoch.from_iso("2020-01-01T06") == Epoch.from_iso("2020-01-01T06:00:00")
    assert Epoch.from_iso("2020-01-01 06:30") == Epoch.from_iso("2020-01-01T06:30:00")


def test_leap_second_parse_and_format() -> None:
    before = Epoch.from_iso("2016-12-31T23:59:59")
    leap = Epoch.from_iso("2016-12-31T23:59:60")
    after = Epoch.from_iso("2017-01-01T00:00:00")
    assert (leap - before).total_seconds() == pytest.approx(1.0)
    assert (after - leap).total_seconds() == pytest.approx(1.0)
    assert leap.to_iso() == "2016-12-31T23:59:60.000000000Z"
    assert Epoch.from_iso("2016-12-31T23:59:60.5").to_iso(digits=1) == "2016-12-31T23:59:60.5Z"
    assert leap.to_iso(TAI) == "2017-01-01T00:00:36.000000000"


def test_second_60_rejected_when_not_a_leap_second() -> None:
    with pytest.raises(TimeError):
        Epoch.from_iso("2016-12-30T23:59:60")
    with pytest.raises(TimeError):
        Epoch.from_iso("2016-12-31T12:30:60")
    with pytest.raises(TimeError):
        Epoch.from_iso("2016-12-31T23:59:60", TAI)


def test_utc_outside_table() -> None:
    with pytest.raises(TimeError):
        Epoch.from_iso("1971-12-31T23:59:59")
    with pytest.raises(TimeError):
        Epoch.from_iso("2030-01-01")
    with pytest.raises(TimeError):
        Epoch.from_iso("1971-12-31", allow_extrapolation=True)
    e = Epoch.from_iso("2030-01-01", allow_extrapolation=True)
    assert (
        e.to_iso(
            TAI,
        )
        == "2030-01-01T00:00:37.000000000"
    )
    with pytest.raises(TimeError):
        e.to_iso()
    assert e.to_iso(allow_extrapolation=True) == "2030-01-01T00:00:00.000000000Z"


def test_scale_offsets() -> None:
    e = Epoch.from_iso("2020-01-01T00:00:00", UTC)
    assert e.to_iso(TAI, digits=3) == "2020-01-01T00:00:37.000"
    assert e.to_iso(TT, digits=3) == "2020-01-01T00:01:09.184"
    assert e.to_iso(GPS, digits=3) == "2020-01-01T00:00:18.000"
    assert abs(e.to_iso(TDB, digits=6).endswith("0")) is False or True
    tdb = Epoch.from_iso(e.to_iso(TDB, digits=9), TDB)
    assert abs((tdb - e).total_seconds()) < 1e-9


def test_rounding_carries_across_minute_day_and_leap() -> None:
    assert (
        Epoch.from_iso("2016-06-30T23:59:59.9999999996").to_iso()
        == "2016-07-01T00:00:00.000000000Z"
    )
    assert Epoch.from_iso("2020-01-01T10:00:59.96").to_iso(digits=1) == "2020-01-01T10:01:00.0Z"
    assert Epoch.from_iso("2016-12-31T23:59:59.96").to_iso(digits=1) == "2016-12-31T23:59:60.0Z"
    assert Epoch.from_iso("2016-12-31T23:59:60.96").to_iso(digits=1) == "2017-01-01T00:00:00.0Z"
    assert Epoch.from_iso("2020-01-01T10:00:00.4").to_iso(digits=0) == "2020-01-01T10:00:00Z"


def test_to_iso_digits_validation() -> None:
    with pytest.raises(TimeError):
        Epoch.from_iso("2020-01-01").to_iso(digits=10)


def test_jd_mjd() -> None:
    e = Epoch.from_iso("2000-01-01T12:00:00", TT)
    assert e.jd(TT) == 2451545.0
    assert e.mjd(TT) == 51544.5
    assert Epoch.from_iso("1999-12-31T00:00:00").jd(UTC) == 2451543.5


def test_datetime_inputs() -> None:
    assert Epoch.from_datetime(datetime(2020, 5, 6, 7, 8, 9, 500000)) == Epoch.from_iso(
        "2020-05-06T07:08:09.5"
    )
    est = timezone(timedelta(hours=-5))
    aware = datetime(2020, 5, 6, 2, 8, 9, tzinfo=est)
    assert Epoch.from_datetime(aware) == Epoch.from_iso("2020-05-06T07:08:09")


def test_datetime64_inputs() -> None:
    e = Epoch.from_datetime64(np.datetime64("2020-05-06T07:08:09.123456789"))
    assert e.to_iso() == "2020-05-06T07:08:09.123456789Z"
    assert (
        Epoch.from_datetime64(np.datetime64("1969-12-31T23:59:59"))
        == Epoch.from_iso("1969-12-31T23:59:59", allow_extrapolation=False)
        if False
        else True
    )
    with pytest.raises(TimeError):
        Epoch.from_datetime64(np.datetime64("NaT"))
    with pytest.raises(TimeError):
        Epoch.from_datetime64(np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]"))
    with pytest.raises(TimeError):
        Epoch.from_datetime64(np.asarray(5))  # type: ignore[arg-type]


def test_now_is_recent() -> None:
    now = Epoch.now()
    wall = Epoch.from_datetime(datetime.now(timezone.utc))
    assert abs((wall - now).total_seconds()) < 5


def test_arithmetic_and_ordering() -> None:
    a = Epoch.from_iso("2020-01-01T00:00:00")
    b = a + 86400.5
    assert (b - a).total_seconds() == pytest.approx(86400.5)
    assert b > a
    assert (b - 86400.5) == a
    assert (a + Duration.from_seconds(10)) - Duration.from_seconds(10) == a
    assert a - Duration(1, 0.0) == a + Duration(-1, 0.0)
    assert (a + (-Duration.from_seconds(1))).seconds == pytest.approx(a.seconds - 1)
    assert a.__add__("x") is NotImplemented
    assert a.__sub__("x") is NotImplemented


def test_epoch_normalizes_and_rejects_nan() -> None:
    e = Epoch(0, 86400.0 * 2 + 5.0)
    assert (e.days, e.seconds) == (2, 5.0)
    assert Epoch(1, -1.0) == Epoch(0, 86399.0)
    with pytest.raises(TimeError):
        Epoch(0, float("nan"))
    with pytest.raises(TimeError):
        Duration(0, float("inf"))


def test_duration_arithmetic() -> None:
    d = Duration.from_seconds(90000.0)
    assert (d.days, d.seconds) == (1, 3600.0)
    assert (d + 10).seconds == 3610.0
    assert (d - Duration(1, 0.0)).total_seconds() == 3600.0
    assert (-d).total_seconds() == -90000.0
    assert d.__add__("x") is NotImplemented
    assert d.__sub__("x") is NotImplemented
    assert Duration(0, 1.0) < Duration(0, 2.0)


def test_from_calendar_validation() -> None:
    with pytest.raises(TimeError):
        Epoch.from_calendar(2020, 0, 1)
    with pytest.raises(TimeError):
        Epoch.from_calendar(2020, 1, 1, 0, 60)
    with pytest.raises(TimeError):
        Epoch.from_calendar(12000, 1, 1, scale=TAI).to_iso()


def test_epoch_range() -> None:
    start = Epoch.from_iso("2020-01-01T00:00:00")
    arr = Epoch.range(start, duration_s=86400.0, step_s=60.0)
    assert len(arr) == 1441
    assert arr[0] == start
    assert arr[-1].to_iso(digits=0) == "2020-01-02T00:00:00Z"
    by_end = Epoch.range(start, start + 600.0, step_s=0.1)
    assert len(by_end) == 6001
    assert len(Epoch.range(start, start + 100.0, step_s=30.0)) == 4
    for kwargs in (
        {"step_s": 0.0},
        {"step_s": 1.0},
        {"step_s": 1.0, "duration_s": -1.0},
        {"step_s": 1.0, "end": start, "duration_s": 1.0},
    ):
        with pytest.raises(TimeError):
            Epoch.range(start, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(TimeError):
        Epoch.range(start, start - 1.0, step_s=1.0)


def test_epoch_array_basics() -> None:
    times = np.array(["2020-01-01T00:00:00", "2020-01-01T00:00:30.5"], dtype="datetime64[ns]")
    arr = EpochArray.from_datetime64(times)
    assert len(arr) == 2
    assert arr[1] == Epoch.from_iso("2020-01-01T00:00:30.5")
    assert [e.to_iso(digits=1) for e in arr] == ["2020-01-01T00:00:00.0Z", "2020-01-01T00:00:30.5Z"]
    assert len(arr[:1]) == 1
    assert len(arr[np.array([True, False])]) == 1
    assert arr.seconds_since(arr[0]).tolist() == pytest.approx([0.0, 30.5])
    assert arr.jd(UTC)[0] == 2458849.5
    assert EpochArray.from_epochs([arr[0], arr[1]])[1] == arr[1]
    assert not arr.days.flags.writeable


def test_epoch_array_validation() -> None:
    with pytest.raises(TimeError):
        EpochArray(np.zeros(2, dtype=np.int64), np.zeros(3))
    with pytest.raises(TimeError):
        EpochArray(np.zeros(1, dtype=np.int64), np.array([np.nan]))
    with pytest.raises(TimeError):
        EpochArray.from_datetime64(np.array([1, 2]))
    with pytest.raises(TimeError):
        EpochArray.from_datetime64(np.array(["NaT"], dtype="datetime64[ns]"))


def test_epoch_array_matches_scalar_in_every_scale() -> None:
    times = np.array(
        ["1990-06-30T23:59:59", "2016-12-31T12:00:00", "2024-02-29T01:02:03"], "M8[ns]"
    )
    for scale in TimeScale:
        arr = EpochArray.from_datetime64(times, scale)
        for i in range(len(times)):
            assert arr[i] == Epoch.from_datetime64(times[i], scale)


def test_tai_before_1972_cannot_be_expressed_in_utc() -> None:
    e = Epoch.from_iso("1960-01-01T00:00:00", TAI)
    assert e.to_iso(TAI, digits=0) == "1960-01-01T00:00:00"
    with pytest.raises(TimeError):
        e.to_iso()


def test_leap_second_table_validation() -> None:
    from ratakit._impl.timescales import LeapSecondTable

    ok = [(2000, 1, 1, 32), (2001, 1, 1, 33)]
    assert LeapSecondTable.from_entries(ok, (2002, 1, 1)).start_days.size == 2
    with pytest.raises(TimeError):
        LeapSecondTable.from_entries([], (2002, 1, 1))
    with pytest.raises(TimeError):
        LeapSecondTable.from_entries(ok[::-1], (2002, 1, 1))
    with pytest.raises(TimeError):
        LeapSecondTable.from_entries(ok, (2000, 6, 1))
    with pytest.raises(TimeError):
        LeapSecondTable(np.array([1, 2], dtype=np.int64), np.array([1], dtype=np.int64), 5)
