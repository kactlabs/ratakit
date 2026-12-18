import math
from pathlib import Path

import numpy as np
import pytest

from ratakit import (
    AnomalyType,
    ApsideDetector,
    Drag,
    EclipseDetector,
    ElevationDetector,
    ElevationMask,
    Epoch,
    EpochArray,
    EventError,
    Frame,
    FunctionDetector,
    GroundStation,
    Keplerian,
    KeplerPropagator,
    NodeDetector,
    NumericalPropagator,
    Pass,
    PointMassGravity,
    PropagationError,
    Sgp4Propagator,
    State,
    StateArray,
    find_events,
    find_passes,
    parse_tle_file,
    passes_to_array,
    transform_states,
)

EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
CIRCULAR = Keplerian(7.0e6, 0.0, 0.9, 0.3, 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF)
ECCENTRIC = Keplerian(8.0e6, 0.1, 0.9, 0.3, 0.5, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF)
TORONTO = GroundStation("Toronto", 43.65, -79.38, 76.0, ElevationMask.constant(10.0))
ISS = parse_tle_file(
    (Path(__file__).resolve().parents[1] / "data" / "orekit" / "iss_events.tle").read_text()
)[0]


# ---- elevation masks -------------------------------------------------------------------------
def test_constant_and_table_masks() -> None:
    assert ElevationMask.constant(5.0).minimum_elevation_rad([0.0, 3.0])[1] == math.radians(5.0)
    mask = ElevationMask.table([0.0, 90.0, 180.0, 270.0], [10.0, 20.0, 10.0, 0.0])
    deg = np.degrees(mask.minimum_elevation_rad(np.radians([45.0, 90.0, 315.0, 360.0, -45.0])))
    np.testing.assert_allclose(deg, [15.0, 20.0, 5.0, 10.0, 5.0])  # linear and wrapping at 360


@pytest.mark.parametrize(
    ("az", "el"),
    [
        ([0.0, 0.0], [1.0, 2.0]),
        ([0.0, 400.0], [1.0, 2.0]),
        ([0.0], [95.0]),
        ([], []),
        ([0.0, 1.0], [1.0]),
    ],
)
def test_mask_table_validation(az: list[float], el: list[float]) -> None:
    with pytest.raises(EventError):
        ElevationMask.table(az, el)
    with pytest.raises(EventError):
        ElevationMask.constant(91.0)


# ---- look angles -----------------------------------------------------------------------------
def _over(station: GroundStation, east: float, north: float, up: float) -> State:
    lat, lon = math.radians(station.lat_deg), math.radians(station.lon_deg)
    basis = np.array(
        [
            [-math.sin(lon), math.cos(lon), 0.0],
            [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)],
            [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
        ]
    )
    pos = station.position_itrf_m + basis.T @ np.array([east, north, up])
    vel = basis.T @ np.array([0.0, 0.0, 100.0])  # climbing at 100 m/s
    return State(EPOCH, Frame.ITRF, np.r_[pos, vel])


def test_look_angles_in_each_direction() -> None:
    station = TORONTO
    overhead = station.look_angles(_over(station, 0.0, 0.0, 5e5))
    assert overhead.elevation_rad[0] == pytest.approx(math.pi / 2)
    assert overhead.range_m[0] == pytest.approx(5e5)
    assert overhead.range_rate_mps[0] == pytest.approx(100.0)
    for east, north, azimuth in (
        (0.0, 1e6, 0.0),
        (1e6, 0.0, 90.0),
        (0.0, -1e6, 180.0),
        (-1e6, 0.0, 270.0),
    ):
        angles = station.look_angles(_over(station, east, north, 0.0))
        assert math.degrees(angles.azimuth_rad[0]) == pytest.approx(azimuth, abs=1e-9)
        assert angles.elevation_rad[0] == pytest.approx(0.0, abs=1e-12)
    assert station.geodetic.lat_deg == pytest.approx(43.65)


def test_look_angles_accept_any_frame_and_arrays() -> None:
    itrf = _over(TORONTO, 3e5, 2e5, 4e5)
    gcrf_pv = transform_states(itrf.pv, EPOCH, Frame.ITRF, Frame.GCRF)
    from_gcrf = TORONTO.look_angles(State(EPOCH, Frame.GCRF, gcrf_pv))
    direct = TORONTO.look_angles(itrf)
    for a, b in zip(from_gcrf, direct, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)
    epochs = EpochArray.from_epochs([EPOCH, EPOCH])
    both = TORONTO.look_angles(StateArray(epochs, Frame.ITRF, np.tile(itrf.pv, (2, 1))))
    assert both.elevation_rad.shape == (2,)


# ---- detectors -------------------------------------------------------------------------------
def test_detector_labels_and_validation() -> None:
    assert ElevationDetector(TORONTO).label(True) == "AOS"
    assert ElevationDetector(TORONTO).label(False) == "LOS"
    assert EclipseDetector("penumbra").label(False) == "penumbra entry"
    assert NodeDetector().label(True) == "ascending node"
    assert ApsideDetector().label(False) == "apogee"
    assert FunctionDetector(lambda s: s.pv[:, 0], name="x").label(True) == "x increasing"
    with pytest.raises(EventError):
        NodeDetector(direction=2)
    with pytest.raises(EventError):
        EclipseDetector("antumbra")  # type: ignore[arg-type]
    bad = FunctionDetector(lambda s: np.zeros(3))
    states = KeplerPropagator(CIRCULAR).propagate(Epoch.range(EPOCH, duration_s=60.0, step_s=60.0))
    with pytest.raises(EventError, match="one value per state"):
        bad.g(states)


# ---- event search ----------------------------------------------------------------------------
def test_nodes_of_a_circular_orbit_are_half_a_period_apart() -> None:
    prop = KeplerPropagator(CIRCULAR)  # starts at the ascending node
    period = CIRCULAR.period_s
    events = find_events(prop, NodeDetector(), EPOCH + 10.0, EPOCH + 3.1 * period)
    times = np.array([(e.epoch - EPOCH).total_seconds() for e in events])
    expected = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) * period
    np.testing.assert_allclose(times, expected, atol=1e-3)
    assert [e.label for e in events[:2]] == ["descending node", "ascending node"]
    assert all(e.state.frame is Frame.GCRF and abs(e.state.pv[2]) < 10.0 for e in events)
    ascending = find_events(prop, NodeDetector(direction=1), EPOCH + 10.0, EPOCH + 3.1 * period)
    assert len(ascending) == 3 and all(e.increasing for e in ascending)


def test_apsides_of_an_eccentric_orbit() -> None:
    prop = KeplerPropagator(ECCENTRIC)  # starts at perigee
    period = ECCENTRIC.period_s
    events = find_events(prop, ApsideDetector(), EPOCH + 10.0, EPOCH + 2.2 * period)
    labels = [e.label for e in events]
    times = np.array([(e.epoch - EPOCH).total_seconds() for e in events])
    assert labels == ["apogee", "perigee", "apogee", "perigee"]
    np.testing.assert_allclose(times, np.array([0.5, 1.0, 1.5, 2.0]) * period, atol=1e-3)


def test_crossing_pair_inside_one_sampling_interval_is_found() -> None:
    # g is positive only for 30 s around t = 1000 s; samples every 60 s never see it positive.
    def g(states: StateArray) -> np.ndarray:
        t = states.epochs.seconds_since(EPOCH)
        out: np.ndarray = 15.0**2 - (t - 1000.0) ** 2
        return out

    events = find_events(KeplerPropagator(CIRCULAR), FunctionDetector(g), EPOCH, EPOCH + 3000.0)
    times = [(e.epoch - EPOCH).total_seconds() for e in events]
    np.testing.assert_allclose(times, [985.0, 1015.0], atol=1e-3)
    assert [e.increasing for e in events] == [True, False]


def test_multiple_detectors_are_merged_in_time_order() -> None:
    prop = KeplerPropagator(ECCENTRIC)
    events = find_events(prop, [NodeDetector(), ApsideDetector()], EPOCH + 1.0, EPOCH + 86400.0)
    epochs = [e.epoch for e in events]
    assert epochs == sorted(epochs)
    assert {e.detector.name for e in events} == {"node (GCRF)", "apside"}


def test_numerical_propagator_events_use_one_integration() -> None:
    numerical = NumericalPropagator(CIRCULAR.to_state(), [PointMassGravity()])
    kepler = KeplerPropagator(CIRCULAR)
    end = EPOCH + 3 * CIRCULAR.period_s - 100.0
    a = find_events(numerical, NodeDetector(), EPOCH + 10.0, end)
    b = find_events(kepler, NodeDetector(), EPOCH + 10.0, end)
    assert len(a) == len(b) == 5
    assert max(abs((x.epoch - y.epoch).total_seconds()) for x, y in zip(a, b, strict=True)) < 1e-3


def test_search_argument_validation() -> None:
    prop = KeplerPropagator(CIRCULAR)
    with pytest.raises(EventError):
        find_events(prop, NodeDetector(), EPOCH, EPOCH)
    with pytest.raises(EventError):
        find_events(prop, NodeDetector(), EPOCH, EPOCH + 100.0, max_check_s=0.0)
    with pytest.raises(EventError):
        find_passes(prop, TORONTO, EPOCH, EPOCH + 100.0, threshold_s=-1.0)


# ---- passes ----------------------------------------------------------------------------------
def test_passes_are_ordered_and_consistent() -> None:
    sat = Sgp4Propagator(ISS)
    passes = find_passes(sat, TORONTO, ISS.epoch, ISS.epoch + 2 * 86400.0)
    assert len(passes) >= 8
    for p in passes:
        assert p.aos < p.tca < p.los
        assert p.max_elevation_deg > 10.0
        assert 0.0 < p.duration_s < 900.0
        rise = TORONTO.look_angles(sat.propagate(p.aos)).elevation_rad[0]
        assert math.degrees(rise) == pytest.approx(10.0, abs=1e-4)
    assert [p.aos for p in passes] == sorted(p.aos for p in passes)


def test_pass_in_progress_at_the_start_is_not_returned() -> None:
    sat = Sgp4Propagator(ISS)
    full = find_passes(sat, TORONTO, ISS.epoch, ISS.epoch + 86400.0)
    mid = full[0].tca
    later = find_passes(sat, TORONTO, mid, ISS.epoch + 86400.0)
    assert later[0].aos > mid
    assert abs((later[0].aos - full[1].aos).total_seconds()) < 2e-3
    assert len(later) == len(full) - 1


def test_passes_to_structured_array() -> None:
    sat = Sgp4Propagator(ISS)
    passes = find_passes(sat, TORONTO, ISS.epoch, ISS.epoch + 86400.0)
    table = passes_to_array(passes)
    assert table.dtype.names == ("aos", "los", "tca", "max_elevation_deg", "duration_s")
    assert len(table) == len(passes)
    assert str(table["aos"][0]) == passes[0].aos.to_iso(digits=9)[:-1]
    np.testing.assert_allclose(table["duration_s"], [p.duration_s for p in passes])
    leap = Epoch.from_iso("2016-12-31T23:59:60.5")
    with pytest.raises(EventError, match="leap second"):
        passes_to_array([Pass(leap, leap + 100.0, leap + 50.0, 0.5)])
    assert passes_to_array([]).shape == (0,)


# ---- numerical ephemeris ---------------------------------------------------------------------
def test_numerical_ephemeris_span_and_errors() -> None:
    prop = NumericalPropagator(CIRCULAR.to_state(), [PointMassGravity()])
    eph = prop.ephemeris(EPOCH - 600.0, EPOCH + 3600.0)
    np.testing.assert_array_equal(eph.propagate(EPOCH).pv, CIRCULAR.to_state().pv)
    epochs = Epoch.range(EPOCH - 600.0, duration_s=4200.0, step_s=600.0)
    np.testing.assert_allclose(eph.propagate(epochs).pv, prop.propagate(epochs).pv, atol=1e-6)
    assert eph.propagate(EPOCH + 60.0, Frame.ITRF).frame is Frame.ITRF
    with pytest.raises(PropagationError, match="outside the ephemeris span"):
        eph.propagate(EPOCH + 4000.0)
    with pytest.raises(PropagationError, match="must not precede"):
        prop.ephemeris(EPOCH, EPOCH - 1.0)
    low = Keplerian(
        6.378137e6 + 140e3, 0.0, 0.5, 0.0, 0.0, 0.0, AnomalyType.TRUE, EPOCH, Frame.GCRF
    )
    decaying = NumericalPropagator(
        low.to_state(),
        [PointMassGravity(), Drag(area_m2=10.0, cd=2.2, mass_kg=1.0, model="exponential")],
    )
    with pytest.raises(PropagationError, match="stopped early"):
        decaying.ephemeris(EPOCH, EPOCH + 7200.0)
