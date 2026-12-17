import pytest
from hypothesis import given
from hypothesis import strategies as st

from ratakit import Epoch, Tle, TleError, parse_tle_file
from ratakit.io.tle import _checksum

L1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
L2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
ISS1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
ISS2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"


def _with_checksum(body: str) -> str:
    return body + str(_checksum(body))


def _edit(line: str, col: int, text: str) -> str:
    """Replace characters starting at 1-based ``col`` and fix the checksum."""
    body = line[:68]
    body = body[: col - 1] + text + body[col - 1 + len(text) :]
    return _with_checksum(body)


def test_parse_fields_vallado_example() -> None:
    t = Tle.from_lines(L1, L2)
    assert t.satellite_number == 5
    assert t.classification == "U"
    assert t.international_designator == "58002B"
    assert t.epoch.to_iso(digits=6) == "2000-06-27T18:50:19.733568Z"
    assert t.mean_motion_dot_rev_per_day2 == pytest.approx(2.3e-7)
    assert t.mean_motion_ddot_rev_per_day3 == 0.0
    assert t.bstar_per_earth_radius == pytest.approx(0.28098e-4)
    assert (t.ephemeris_type, t.element_set_number) == (0, 475)
    assert t.inclination_deg == 34.2682
    assert t.raan_deg == 348.7242
    assert t.eccentricity == pytest.approx(0.1859667)
    assert t.argp_deg == 331.7664
    assert t.mean_anomaly_deg == 19.3264
    assert t.mean_motion_rev_per_day == 10.82419157
    assert t.revolution_number == 41366
    assert t.name is None


def test_parse_iss_example_negative_bstar() -> None:
    t = Tle.from_lines(ISS1, ISS2, name="ISS (ZARYA)")
    assert t.name == "ISS (ZARYA)"
    assert t.bstar_per_earth_radius == pytest.approx(-0.11606e-4)
    assert t.mean_motion_dot_rev_per_day2 == pytest.approx(-2.182e-5)
    assert t.epoch.to_iso(digits=6) == "2008-09-20T12:25:40.104192Z"


@pytest.mark.parametrize(("l1", "l2"), [(L1, L2), (ISS1, ISS2)])
def test_to_lines_round_trip_exact(l1: str, l2: str) -> None:
    assert Tle.from_lines(l1, l2).to_lines() == (l1, l2)


def test_epoch_year_pivot_and_day_rollover() -> None:
    old = Tle.from_lines(_edit(L1, 19, "99"), L2)
    assert old.epoch.to_iso(digits=0).startswith("1999-")
    new = Tle.from_lines(_edit(L1, 19, "26"), L2)
    assert new.epoch.to_iso(digits=0).startswith("2026-")
    with pytest.raises(TleError, match="valid UTC time"):  # years 57-99 mean 1957-1999
        Tle.from_lines(_edit(L1, 19, "57"), L2)
    first_day = Tle.from_lines(_edit(_edit(L1, 19, "24"), 21, "001.00000000"), L2)
    assert first_day.epoch.to_iso(digits=0) == "2024-01-01T00:00:00Z"
    leap_day = Tle.from_lines(_edit(_edit(L1, 19, "24"), 21, "366.50000000"), L2)
    assert leap_day.epoch.to_iso(digits=0) == "2024-12-31T12:00:00Z"


def test_epoch_formatting_carries_rounding_into_next_day_and_year() -> None:
    t = Tle.from_lines(L1, L2)
    near_midnight = Tle(
        **{**t.__dict__, "epoch": Epoch.from_iso("2023-12-31T23:59:59.9999999")}  # type: ignore[arg-type]
    )
    line1, _ = near_midnight.to_lines()
    assert line1[18:32] == "24001.00000000"
    assert (
        Tle.from_lines(*near_midnight.to_lines()).epoch.to_iso(digits=0) == "2024-01-01T00:00:00Z"
    )


def test_blank_optional_integer_fields_are_zero() -> None:
    l1 = _edit(_edit(L1, 63, " "), 65, "    ")
    t = Tle.from_lines(l1, L2)
    assert (t.ephemeris_type, t.element_set_number) == (0, 0)


# ---- errors name the line and column ----------------------------------------------------
@pytest.mark.parametrize(
    ("line1", "line2", "fragment"),
    [
        (L1[:-1], L2, "line 1, column 69: line has 68 characters"),
        (L1 + " ", L2, None),  # trailing blank is tolerated
        (L1, L2 + "0", "line 2, column 70: line has 70 characters"),
        (L1[:-1] + "9", L2, "line 1, column 69: checksum is 9, expected 3"),
        (L1, L2[:-1] + "9", "line 2, column 69: checksum is 9, expected 7"),
        ("2" + L1[1:], L2, "line 1, column 1: line must start with '1'"),
        (L1, "1" + L2[1:], "line 2, column 1: line must start with '2'"),
        (_edit(L1, 2, "X"), L2, "line 1, column 2: expected a blank"),
        (_edit(L1, 18, "X"), L2, "line 1, column 18: expected a blank"),
        (_edit(L1, 8, "Z"), L2, "line 1, column 8: classification"),
        (_edit(L1, 3, "0000A"), L2, "line 1, columns 3-7: satellite number must be digits"),
        (L1, _edit(L2, 3, "00006"), "line 2, columns 3-7: satellite number differs"),
        (_edit(L1, 19, "2X"), L2, "line 1, columns 19-20: epoch year must be digits"),
        (_edit(L1, 21, "400.00000000"), L2, "line 1, columns 21-32: epoch day 400.00000000"),
        (_edit(L1, 21, "abc.defghijk"), L2, "line 1, columns 21-32: epoch day must be a number"),
        (_edit(L1, 34, "-.0000x112"), L2, "line 1, columns 34-43: first derivative"),
        (_edit(L1, 45, " 28X98-4"), L2, "line 1, columns 45-52: second derivative"),
        (_edit(L1, 54, "10000-x"), L2, "line 1, columns 54-61: B* drag term"),
        (L1, _edit(L2, 9, "99.99a99"), "line 2, columns 9-16: inclination must be a number"),
        (L1, _edit(L2, 9, "181.0000"), "line 2, columns 9-16: inclination 181.0 is outside"),
        (L1, _edit(L2, 18, "360.0000"), "line 2, columns 18-25: RAAN"),
        (L1, _edit(L2, 27, "18596x7"), "line 2, columns 27-33: eccentricity must be 7 digits"),
        (L1, _edit(L2, 35, "361.0000"), "line 2, columns 35-42: argument of perigee"),
        (L1, _edit(L2, 44, "360.0000"), "line 2, columns 44-51: mean anomaly"),
        (L1, _edit(L2, 53, " 0.00000000"), "line 2, columns 53-63: mean motion must be positive"),
        (L1, _edit(L2, 53, "nan.0000000"), "line 2, columns 53-63: mean motion"),
    ],
)
def test_malformed_lines_raise_descriptive_errors(
    line1: str, line2: str, fragment: str | None
) -> None:
    if fragment is None:
        Tle.from_lines(line1, line2)
        return
    with pytest.raises(TleError) as info:
        Tle.from_lines(line1, line2)
    assert fragment in str(info.value)


def test_checksum_can_be_disabled_for_legacy_data() -> None:
    bad = L1[:-1] + "9"
    assert Tle.from_lines(bad, L2, verify_checksum=False).satellite_number == 5
    assert len(parse_tle_file(f"{bad}\n{L2}\n", verify_checksum=False)) == 1


def test_epoch_outside_utc_range_is_a_tle_error() -> None:
    with pytest.raises(TleError, match="line 1, columns 19-32: epoch is not a valid UTC time"):
        Tle.from_lines(_edit(L1, 19, "70"), L2)
    with pytest.raises(TleError, match="line 1, columns 19-32: epoch is not a valid UTC time"):
        Tle.from_lines(_edit(L1, 19, "28"), L2)  # after the leap-second table expiry


def test_dataclass_validation() -> None:
    t = Tle.from_lines(L1, L2)
    for field, bad in (
        ("inclination_deg", 200.0),
        ("eccentricity", 1.0),
        ("mean_motion_rev_per_day", 0.0),
        ("satellite_number", 100000),
        ("classification", "UU"),
        ("revolution_number", -1),
    ):
        with pytest.raises(TleError):
            Tle(**{**t.__dict__, field: bad})  # type: ignore[arg-type]


def test_to_lines_rejects_unrepresentable_values() -> None:
    t = Tle.from_lines(L1, L2)
    with pytest.raises(TleError):
        Tle(**{**t.__dict__, "mean_motion_dot_rev_per_day2": 1.5}).to_lines()  # type: ignore[arg-type]
    with pytest.raises(TleError):
        Tle(**{**t.__dict__, "bstar_per_earth_radius": 1e12}).to_lines()  # type: ignore[arg-type]
    with pytest.raises(TleError, match="leap second"):
        Tle(**{**t.__dict__, "epoch": Epoch.from_iso("2016-12-31T23:59:60")}).to_lines()  # type: ignore[arg-type]
    with pytest.raises(TleError, match="UTC"):
        Tle(
            **{**t.__dict__, "epoch": Epoch.from_iso("2030-01-01", allow_extrapolation=True)}
        ).to_lines()  # type: ignore[arg-type]


# ---- files --------------------------------------------------------------------------------
def test_parse_two_line_file() -> None:
    tles = parse_tle_file(f"{L1}\n{L2}\n\n{ISS1}\r\n{ISS2}\r\n")
    assert [t.satellite_number for t in tles] == [5, 25544]
    assert all(t.name is None for t in tles)


def test_parse_three_line_file_returns_one_tle_per_object() -> None:
    text = f"VANGUARD 1\n{L1}\n{L2}\n0 ISS (ZARYA)\n{ISS1}\n{ISS2}\n"
    tles = parse_tle_file(text)
    assert [(t.name, t.satellite_number) for t in tles] == [
        ("VANGUARD 1", 5),
        ("ISS (ZARYA)", 25544),
    ]


def test_parse_mixed_named_and_unnamed() -> None:
    tles = parse_tle_file(f"{L1}\n{L2}\nISS\n{ISS1}\n{ISS2}\n")
    assert [t.name for t in tles] == [None, "ISS"]


def test_parse_file_errors_identify_the_object() -> None:
    with pytest.raises(TleError, match="object 2: TLE line 1, column 69: checksum"):
        parse_tle_file(f"{L1}\n{L2}\n{ISS1[:-1]}0\n{ISS2}\n")
    with pytest.raises(TleError, match="object 1: expected TLE lines"):
        parse_tle_file(f"NAME\n{L1}\n")
    with pytest.raises(TleError, match="object 2: expected TLE lines"):
        parse_tle_file(f"{L1}\n{L2}\n{ISS1}\n")
    assert parse_tle_file("") == [] and parse_tle_file("\n  \n") == []


@given(
    st.integers(0, 99999),
    st.floats(0.0, 180.0),
    st.floats(0.0, 359.9999),
    st.floats(0.0, 0.9999999),
    st.floats(0.0, 359.9999),
    st.floats(0.0, 359.9999),
    st.floats(0.05, 17.0),
    st.one_of(st.just(0.0), st.floats(1e-9, 1e-3), st.floats(-1e-3, -1e-9)),
    st.integers(0, 99999),
)
def test_format_parse_round_trip_property(
    satnum: int,
    inc: float,
    raan: float,
    ecc: float,
    argp: float,
    ma: float,
    n: float,
    bstar: float,
    rev: int,
) -> None:
    t = Tle(
        satnum,
        Epoch.from_iso("2021-05-17T08:30:15.123456"),
        round(inc, 4),
        round(raan, 4),
        round(ecc, 7),
        round(argp, 4),
        round(ma, 4),
        round(n, 8),
        bstar_per_earth_radius=float(f"{bstar:.4e}"),
        revolution_number=rev,
    )
    back = Tle.from_lines(*t.to_lines())
    assert back.satellite_number == t.satellite_number
    assert back.inclination_deg == t.inclination_deg
    assert back.eccentricity == pytest.approx(t.eccentricity, abs=1e-7)
    assert back.mean_motion_rev_per_day == t.mean_motion_rev_per_day
    assert back.revolution_number == t.revolution_number
    assert abs((back.epoch - t.epoch).total_seconds()) < 1e-3
    assert back.bstar_per_earth_radius == pytest.approx(
        t.bstar_per_earth_radius, rel=2e-4, abs=1e-12
    )


def test_values_below_the_exponent_range_are_written_as_zero() -> None:
    t = Tle.from_lines(L1, L2)
    tiny = Tle(**{**t.__dict__, "bstar_per_earth_radius": 1e-15})  # type: ignore[arg-type]
    assert Tle.from_lines(*tiny.to_lines()).bstar_per_earth_radius == 0.0
