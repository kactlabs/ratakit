import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ratakit import (
    AnomalyType,
    CcsdsError,
    Epoch,
    EpochArray,
    Frame,
    Keplerian,
    KeplerPropagator,
    Oem,
    Opm,
    State,
    StateArray,
    TimeScale,
    read_oem,
    read_opm,
    write_oem,
    write_opm,
)
from ratakit.io.ccsds import (
    OdmHeader,
    OemCovariance,
    OemMetadata,
    OemSegment,
    OpmManeuver,
    OpmSpacecraft,
    ccsds_frame,
)

EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
CREATED = Epoch.from_iso("2024-03-02T00:00:00")
ORBIT = Keplerian(6.9e6, 0.001, 1.7, 0.7, 1.6, 0.3, AnomalyType.MEAN, EPOCH, Frame.GCRF)
STATES = KeplerPropagator(ORBIT).propagate(Epoch.range(EPOCH, duration_s=600.0, step_s=60.0))

OEM = """\
CCSDS_OEM_VERS = 3.0
CREATION_DATE = 2024-03-02T00:00:00
ORIGINATOR = TEST
META_START
OBJECT_NAME = SAT
OBJECT_ID = 2024-001A
CENTER_NAME = EARTH
REF_FRAME = GCRF
TIME_SYSTEM = UTC
START_TIME = 2024-03-01T12:00:00
STOP_TIME = 2024-061T12:02:00
META_STOP
2024-03-01T12:00:00 7000.0 0.0 0.0 0.0 7.5 0.0
2024-061T12:01:00.5Z 6999.5 450.0 0.0 -0.48 7.49 0.0
2024-03-01T12:02:00 6998.0 900.0 0.0 -0.96 7.45 0.0
"""

OPM = """\
CCSDS_OPM_VERS = 3.0
CREATION_DATE = 2024-03-02T00:00:00
ORIGINATOR = TEST
OBJECT_NAME = SAT
OBJECT_ID = 2024-001A
CENTER_NAME = EARTH
REF_FRAME = EME2000
TIME_SYSTEM = UTC
EPOCH = 2024-03-01T12:00:00
X = 7000.0 [km]
Y = 0.0 [km]
Z = 0.0 [km]
X_DOT = 0.0 [km/s]
Y_DOT = 7.5 [km/s]
Z_DOT = 0.0 [km/s]
"""

KEPLER = """\
SEMI_MAJOR_AXIS = 7000.0 [km]
ECCENTRICITY = 0.001
INCLINATION = 51.6 [deg]
RA_OF_ASC_NODE = 10.0 [deg]
ARG_OF_PERICENTER = 20.0 [deg]
MEAN_ANOMALY = 30.0 [deg]
GM = 398600.4415 [km**3/s**2]
"""


def _replace(text: str, old: str, new: str) -> str:
    assert old in text
    return text.replace(old, new, 1)


# ---- OEM reading ----------------------------------------------------------------------------
def test_read_minimal_oem_with_day_of_year_epochs() -> None:
    oem = read_oem(OEM)
    segment = oem.segments[0]
    assert segment.metadata.stop_time == Epoch.from_iso("2024-03-01T12:02:00")
    assert segment.epochs[1] == Epoch.from_iso("2024-03-01T12:01:00.5")
    np.testing.assert_array_equal(segment.pv[0], [7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0])
    states = segment.to_states()
    assert isinstance(states, StateArray) and states.frame is Frame.GCRF


def test_leap_second_epochs_are_accepted() -> None:
    text = OEM.replace("2024-03-01T12:00:00", "2016-12-31T23:59:59").replace(
        "2024-061T12:01:00.5Z", "2016-12-31T23:59:60.5"
    )
    text = text.replace("2024-061T12:02:00", "2017-001T00:00:01").replace(
        "2024-03-01T12:02:00", "2017-01-01T00:00:01"
    )
    segment = read_oem(text).segments[0]
    assert (segment.epochs[1] - segment.epochs[0]).total_seconds() == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (
            ("OBJECT_ID = 2024-001A\n", ""),
            "OEM line 11: mandatory keyword OBJECT_ID is missing from the metadata",
        ),
        (("STOP_TIME = 2024-061T12:02:00\n", ""), "OEM line 11: mandatory keyword STOP_TIME"),
        (
            ("ORIGINATOR = TEST\n", ""),
            "OEM line 3: mandatory keyword ORIGINATOR is missing from the header",
        ),
        (
            ("CCSDS_OEM_VERS = 3.0", "CCSDS_OEM_VERS = 1.0"),
            "OEM line 1: version '1.0' is not supported",
        ),
        (
            ("CCSDS_OEM_VERS = 3.0", "ORIGINATOR = X"),
            "OEM line 1: the message must start with CCSDS_OEM_VERS",
        ),
        (
            ("OBJECT_NAME = SAT", "OBJECT_NAME = SAT\nOBJECT_NAME = SAT"),
            "OEM line 6: duplicate keyword OBJECT_NAME",
        ),
        (
            ("OBJECT_NAME = SAT", "OBJECT_NAME = SAT\nMASS = 3"),
            "OEM line 6: unexpected keyword MASS in the metadata",
        ),
        (("META_STOP\n", ""), "OEM line 12: META_STOP expected before this line"),
        (
            ("TIME_SYSTEM = UTC", "TIME_SYSTEM = UT1"),
            "OEM line 9: TIME_SYSTEM 'UT1' is not supported",
        ),
        (
            ("START_TIME = 2024-03-01T12:00:00", "START_TIME = 2024-03-01 12:00"),
            "OEM line 10: cannot parse epoch",
        ),
        (
            ("START_TIME = 2024-03-01T12:00:00", "START_TIME = 2024-367T00:00:00"),
            "OEM line 10: day of year 367",
        ),
        (
            ("START_TIME = 2024-03-01T12:00:00", "START_TIME = 2024-02-30T00:00:00"),
            "OEM line 10: invalid epoch",
        ),
        (
            ("STOP_TIME = 2024-061T12:02:00", "STOP_TIME = 2024-061T11:00:00"),
            "OEM line 11: STOP_TIME precedes START_TIME",
        ),
        (
            ("7000.0 0.0 0.0 0.0 7.5 0.0", "7000.0 0.0 0.0 0.0 7.5"),
            "OEM line 13: an ephemeris line needs",
        ),
        (
            ("7000.0 0.0 0.0 0.0 7.5 0.0", "7000.0 x 0.0 0.0 7.5 0.0"),
            "OEM line 13: ephemeris values must be numbers",
        ),
        (
            ("2024-03-01T12:00:00 7000.0", "2024-03-01T11:00:00 7000.0"),
            "OEM line 13: epoch is outside",
        ),
        (("2024-061T12:01:00.5Z", "2024-061T11:59:00Z"), "OEM line 14: epoch is outside"),
        (
            ("2024-03-01T12:02:00 6998.0", "2024-03-01T12:00:30 6998.0"),
            "OEM line 15: epochs must be in increasing order",
        ),
        (("ORIGINATOR = TEST", "ORIGINATOR TEST"), "OEM line 3: expected 'KEYWORD = value'"),
        (
            ("META_STOP", "META_STOP\nCOV_REF_FRAME = RTN"),
            "OEM line 13: unexpected keyword COV_REF_FRAME in ephemeris data",
        ),
    ],
)
def test_oem_errors_name_the_line_and_keyword(edit: tuple[str, str], match: str) -> None:
    with pytest.raises(CcsdsError, match=match):
        read_oem(_replace(OEM, *edit))


def test_oem_structural_errors() -> None:
    with pytest.raises(CcsdsError, match="no META_START segment"):
        read_oem(OEM.split("META_START")[0])
    with pytest.raises(CcsdsError, match="has no META_STOP"):
        read_oem(OEM.split("META_STOP")[0])
    with pytest.raises(CcsdsError, match="no ephemeris lines"):
        read_oem(OEM.split("META_STOP")[0] + "META_STOP\n")
    with pytest.raises(CcsdsError, match="must start with CCSDS_OEM_VERS"):
        read_oem("")
    second = OEM.split("META_START")[1].replace("TIME_SYSTEM = UTC", "TIME_SYSTEM = TAI")
    second = second.replace("12:0", "12:0")
    with pytest.raises(CcsdsError, match="segment 2: TIME_SYSTEM TAI differs from UTC"):
        read_oem(
            OEM
            + "META_START"
            + second.replace("2024-03-01T12:00:00 7000", "2024-03-01T12:00:37 7000")
        )


COVARIANCE_BLOCK = """\
COVARIANCE_START
COMMENT covariance
EPOCH = 2024-03-01T12:01:00
COV_REF_FRAME = RTN
1.0
0.1 2.0
0.2 0.3 3.0
0.01 0.02 0.03 0.004
0.01 0.02 0.03 0.001 0.005
0.01 0.02 0.03 0.001 0.002 0.006
COVARIANCE_STOP
"""


def test_oem_covariance_block() -> None:
    cov = read_oem(OEM + COVARIANCE_BLOCK).segments[0].covariances[0]
    assert cov.ref_frame == "RTN" and cov.comments == ("covariance",)
    assert cov.matrix[0, 0] == 1e6 and cov.matrix[1, 0] == cov.matrix[0, 1] == pytest.approx(1e5)
    assert cov.matrix[5, 4] == pytest.approx(0.002 * 1e6)
    with pytest.raises(CcsdsError, match="covariance row 3 needs 3 values"):
        read_oem(OEM + COVARIANCE_BLOCK.replace("0.2 0.3 3.0", "0.2 0.3"))
    with pytest.raises(CcsdsError, match="has no COVARIANCE_STOP"):
        read_oem(OEM + COVARIANCE_BLOCK.replace("COVARIANCE_STOP\n", ""))
    with pytest.raises(CcsdsError, match="covariance must start with EPOCH"):
        read_oem(OEM + COVARIANCE_BLOCK.replace("EPOCH =", "WHEN ="))
    with pytest.raises(CcsdsError, match="covariance row 6 of 6 expected"):
        read_oem(OEM + COVARIANCE_BLOCK.replace("0.01 0.02 0.03 0.001 0.002 0.006\n", ""))
    with pytest.raises(CcsdsError, match="covariance values must be numbers"):
        read_oem(OEM + COVARIANCE_BLOCK.replace("0.1 2.0", "0.1 two"))


# ---- OEM writing ------------------------------------------------------------------------------
def test_from_states_write_read_round_trip_to_printed_precision() -> None:
    oem = Oem.from_states(
        STATES, "SAT", "2024-001A", "RATAKIT", creation_date=CREATED, interpolation="HERMITE",
        interpolation_degree=5,
    )  # fmt: skip
    text = write_oem(oem)
    back = read_oem(text)
    seg = back.segments[0]
    assert seg.metadata.ref_frame == "GCRF" and seg.metadata.center_name == "EARTH"
    assert seg.metadata.interpolation_degree == 5
    printed_pos = np.array(
        [[float(f"{v / 1000:.6f}") * 1000 for v in row[:3]] for row in STATES.pv]
    )
    printed_vel = np.array(
        [[float(f"{v / 1000:.9f}") * 1000 for v in row[3:]] for row in STATES.pv]
    )
    np.testing.assert_array_equal(seg.pv[:, :3], printed_pos)
    np.testing.assert_array_equal(seg.pv[:, 3:], printed_vel)
    assert write_oem(back) == text
    assert np.abs(seg.pv[:, :3] - STATES.pv[:, :3]).max() <= 5e-4  # half of 1 mm


@given(st.lists(st.floats(-5e7, 5e7), min_size=6, max_size=6))
@settings(max_examples=100, deadline=None)
def test_any_state_round_trips_exactly_to_the_printed_digits(values: list[float]) -> None:
    states = StateArray(EpochArray.from_epochs([EPOCH]), Frame.GCRF, [values])
    text = write_oem(Oem.from_states(states, "S", "X", "O", creation_date=CREATED))
    once = read_oem(text)
    assert write_oem(once) == text


def test_time_systems_and_digit_options() -> None:
    oem = Oem.from_states(STATES, "S", "X", "O", time_system=TimeScale.TT, creation_date=CREATED)
    text = write_oem(oem, epoch_digits=3, position_digits=3, velocity_digits=6)
    assert "TIME_SYSTEM = TT" in text and "START_TIME = 2024-03-01T12:01:09.184\n" in text
    back = read_oem(text).segments[0]
    assert abs((back.epochs[0] - EPOCH).total_seconds()) < 1e-9  # TT label -> TAI rounding
    assert abs(back.pv[0, 0] - STATES.pv[0, 0]) <= 0.5


def test_frame_names_for_writing() -> None:
    itrf = STATES.to_frame(Frame.ITRF)
    with pytest.raises(CcsdsError, match="ITRF realization"):
        Oem.from_states(itrf, "S", "X", "O")
    oem = Oem.from_states(itrf, "S", "X", "O", ref_frame="ITRF2014", creation_date=CREATED)
    assert read_oem(write_oem(oem)).segments[0].to_states().frame is Frame.ITRF
    with pytest.raises(CcsdsError, match="does not match"):
        Oem.from_states(STATES, "S", "X", "O", ref_frame="TEME")
    assert ccsds_frame("j2000") is Frame.EME2000 and ccsds_frame("ITRF-93") is Frame.ITRF
    with pytest.raises(CcsdsError, match="not supported"):
        ccsds_frame("MCI")


def test_oem_model_validation() -> None:
    meta = read_oem(OEM).segments[0].metadata
    with pytest.raises(CcsdsError):
        OemSegment(meta, STATES.epochs, STATES.pv[:3])
    with pytest.raises(CcsdsError):
        OemSegment(meta, STATES.epochs, STATES.pv, acceleration=np.zeros((2, 3)))
    with pytest.raises(CcsdsError):
        OemCovariance(EPOCH, np.arange(36.0).reshape(6, 6))  # not symmetric
    with pytest.raises(CcsdsError, match="at least one segment"):
        Oem(OdmHeader("3.0", CREATED, "O"), ())
    tai = OemMetadata("S", "X", "EARTH", "GCRF", TimeScale.TAI, EPOCH, EPOCH + 600.0)
    segments = (
        OemSegment(meta, STATES.epochs[:3], STATES.pv[:3]),
        OemSegment(tai, STATES.epochs, STATES.pv),
    )
    with pytest.raises(CcsdsError, match="same TIME_SYSTEM"):
        Oem(OdmHeader("3.0", CREATED, "O"), segments)


# ---- OPM ----------------------------------------------------------------------------------------
def test_read_minimal_and_full_opm() -> None:
    opm = read_opm(OPM)
    assert opm.keplerian is None and opm.spacecraft is None and opm.covariance is None
    assert opm.to_state().frame is Frame.EME2000
    full = read_opm(
        OPM
        + KEPLER
        + "COMMENT spacecraft\nMASS = 10 [kg]\nDRAG_COEFF = 2.2\n"
        + "MAN_EPOCH_IGNITION = 2024-03-01T13:00:00\nMAN_DURATION = 0 [s]\n"
        + "MAN_DELTA_MASS = -0.1 [kg]\nMAN_REF_FRAME = RTN\nMAN_DV_1 = 0.001 [km/s]\n"
        + "MAN_DV_2 = 0 [km/s]\nMAN_DV_3 = 0 [km/s]\nUSER_DEFINED_COLOR = blue\nCOMMENT trailing\n"
    )
    assert full.keplerian is not None and full.keplerian.anomaly_type is AnomalyType.MEAN
    assert full.spacecraft == OpmSpacecraft(10.0, None, None, None, 2.2, ("spacecraft",))
    assert full.maneuvers[0].dv_mps[0] == pytest.approx(1.0)
    assert full.user_defined == {"COLOR": "blue"}
    assert full.to_state().gm_m3s2 == pytest.approx(3.986004415e14)
    assert write_opm(read_opm(write_opm(full))) == write_opm(full)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (
            OPM.replace("Z_DOT = 0.0 [km/s]\n", ""),
            "OPM line 14: mandatory keyword Z_DOT is missing from the state vector",
        ),
        (
            OPM.replace("TIME_SYSTEM = UTC\n", ""),
            "OPM line 8: mandatory keyword TIME_SYSTEM is missing from the metadata",
        ),
        (
            OPM.replace("X = 7000.0 [km]", "X = 7000.0 [m]"),
            "OPM line 10: X must be in \\[km\\], got \\[m\\]",
        ),
        (OPM.replace("X = 7000.0 [km]", "X = seven [km]"), "OPM line 10: X must be a number"),
        (OPM.replace("X = 7000.0 [km]", "X = nan [km]"), "OPM line 10: X must be finite"),
        (
            OPM + "OBJECT_NAME = B\n",
            "OPM line 16: OBJECT_NAME belongs to the metadata, which must come before the state",
        ),
        (OPM + "COLOR = blue\n", "OPM line 16: unknown keyword COLOR"),
        (
            OPM + "MAN_DURATION = 1 [s]\n",
            "OPM line 16: a maneuver must start with MAN_EPOCH_IGNITION",
        ),
        (
            OPM + "MAN_EPOCH_IGNITION = 2024-03-01T13:00:00\n",
            "OPM line 16: mandatory keyword MAN_DURATION is missing from the maneuver 1",
        ),
        (
            OPM + KEPLER.replace("GM = 398600.4415 [km**3/s**2]\n", ""),
            "OPM line 21: mandatory keyword GM",
        ),
        (OPM + KEPLER + "TRUE_ANOMALY = 1 [deg]\n", "exactly one of TRUE_ANOMALY and MEAN_ANOMALY"),
        (
            OPM + "CX_X = 1 [km**2]\n",
            "OPM line 16: mandatory keyword CY_X is missing from the covariance",
        ),
        (
            OPM + "USER_DEFINED_A = 1\nUSER_DEFINED_A = 2\n",
            "OPM line 17: duplicate keyword USER_DEFINED_A",
        ),
        (OPM + "META_START\n", "OPM line 16: META_START is not valid in an OPM"),
        (
            OPM.replace("CCSDS_OPM_VERS", "CCSDS_OEM_VERS"),
            "OPM line 1: the message must start with CCSDS_OPM_VERS",
        ),
        (OPM.replace("EPOCH = 2024-03-01T12:00:00\n", ""), "mandatory keyword EPOCH"),
    ],
)
def test_opm_errors_name_the_line_and_keyword(text: str, match: str) -> None:
    with pytest.raises(CcsdsError, match=match):
        read_opm(text)


def test_opm_from_state_round_trip() -> None:
    state = ORBIT.to_state()
    opm = Opm.from_state(
        state, "SAT", "2024-001A", "RATAKIT", creation_date=CREATED, spacecraft=OpmSpacecraft(5.0)
    )
    back = read_opm(write_opm(opm))
    np.testing.assert_allclose(back.pv, state.pv, rtol=1e-14)
    assert back.spacecraft is not None and back.spacecraft.mass_kg == 5.0
    assert back.metadata.ref_frame == "GCRF"
    with pytest.raises(CcsdsError, match="Earth-centred"):
        Opm(
            opm.header,
            opm.metadata.__class__("S", "X", "MOON", "GCRF", TimeScale.UTC),
            EPOCH,
            state.pv,
        ).to_state()


def test_opm_model_validation() -> None:
    opm = read_opm(OPM)
    with pytest.raises(CcsdsError):
        Opm(opm.header, opm.metadata, EPOCH, np.zeros(5))
    with pytest.raises(CcsdsError):
        OpmManeuver(EPOCH, 0.0, 0.0, "RTN", np.zeros(2))
    with pytest.raises(CcsdsError):
        read_opm(OPM + KEPLER).keplerian.__class__(
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, AnomalyType.ECCENTRIC, 1.0
        )
    assert isinstance(read_opm(OPM).to_state(), State)
