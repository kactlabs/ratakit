"""Generate Orekit event references for tests/validation/test_events_validation.py.

Requires a JDK and the packages in tests/data/generators/requirements.txt (orekit-jpype), and the
Orekit data archive (``--orekit-data``, see orekit_leo_reference.py). Not run in CI.

    /tmp/orekit_venv/bin/python tests/data/generators/orekit_events_reference.py \
        --orekit-data /tmp/orekit-data.zip

Propagates tests/data/orekit/iss_events.tle with Orekit's TLEPropagator for 7 days from the TLE
epoch and logs, with a 60 s max check and a 1 ms threshold:

* ElevationDetector for a station at 43.65 N, 79.38 W, 76 m with a 10 degree mask (AOS/LOS);
* ElevationExtremumDetector maxima above the mask (time and value of maximum elevation);
* EclipseDetector for the umbra and the penumbra of the WGS84 ellipsoid (DE-440 Sun);
* NodeDetector in GCRF and ApsideDetector.

Output: tests/data/orekit/iss_events.csv with columns
``kind, increasing, t_s, value`` (``t_s`` in seconds after the TLE epoch, ``value`` the elevation
in degrees for maxima, otherwise 0).
"""

import argparse
import math
from pathlib import Path

import orekit_jpype as orekit

OUT = Path(__file__).resolve().parents[1] / "orekit"
STATION = {"lat_deg": 43.65, "lon_deg": -79.38, "alt_m": 76.0, "mask_deg": 10.0}
DURATION_S = 7 * 86400.0
MAX_CHECK_S = 60.0
THRESHOLD_S = 1e-3


def main() -> None:
    """Run the detectors in Orekit and write the CSV fixture."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--orekit-data", required=True, help="orekit-data zip archive")
    args = parser.parse_args()

    orekit.initVM()
    from orekit_jpype.pyhelpers import setup_orekit_data

    setup_orekit_data(filenames=args.orekit_data, from_pip_library=False)

    from org.orekit.bodies import CelestialBodyFactory, GeodeticPoint, OneAxisEllipsoid
    from org.orekit.frames import FramesFactory, TopocentricFrame
    from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
    from org.orekit.propagation.events import (
        ApsideDetector,
        EclipseDetector,
        ElevationDetector,
        ElevationExtremumDetector,
        EventsLogger,
        NodeDetector,
    )
    from org.orekit.propagation.events.handlers import ContinueOnEvent
    from org.orekit.utils import Constants, IERSConventions

    lines = [
        ln
        for ln in (OUT / "iss_events.tle").read_text().splitlines()
        if ln.startswith(("1 ", "2 "))
    ]
    tle = TLE(lines[0], lines[1])
    propagator = TLEPropagator.selectExtrapolator(tle)
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    gcrf = FramesFactory.getGCRF()
    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, itrf
    )
    point = GeodeticPoint(
        math.radians(STATION["lat_deg"]), math.radians(STATION["lon_deg"]), STATION["alt_m"]
    )
    topo = TopocentricFrame(earth, point, "station")
    sun = CelestialBodyFactory.getSun()
    initial = propagator.getInitialState()

    def configure(detector):  # noqa: ANN001, ANN202
        return (
            detector.withMaxCheck(MAX_CHECK_S)
            .withThreshold(THRESHOLD_S)
            .withHandler(ContinueOnEvent())
        )

    detectors = {
        "elevation": configure(
            ElevationDetector(topo).withConstantElevation(math.radians(STATION["mask_deg"]))
        ),
        "elevation_extremum": configure(ElevationExtremumDetector(topo)),
        "umbra": configure(EclipseDetector(sun, Constants.SUN_RADIUS, earth).withUmbra()),
        "penumbra": configure(EclipseDetector(sun, Constants.SUN_RADIUS, earth).withPenumbra()),
        "node": configure(NodeDetector(initial.getOrbit(), gcrf)),
        "apside": configure(ApsideDetector(initial.getOrbit())),
    }
    logger = EventsLogger()
    for detector in detectors.values():
        propagator.addEventDetector(logger.monitorDetector(detector))
    epoch = tle.getDate()
    propagator.propagate(epoch.shiftedBy(DURATION_S))

    rows = []
    for logged in logger.getLoggedEvents():
        detector = logged.getEventDetector()
        kind = next(k for k, d in detectors.items() if d.equals(detector))
        state = logged.getState()
        t = state.getDate().durationFrom(epoch)
        value = 0.0
        if kind == "elevation_extremum":
            if logged.isIncreasing():
                continue  # minimum of elevation
            elevation = topo.getElevation(state.getPosition(), state.getFrame(), state.getDate())
            if math.degrees(elevation) <= STATION["mask_deg"]:
                continue  # maximum below the mask: not a pass
            value = math.degrees(elevation)
        rows.append(f"{kind},{int(logged.isIncreasing())},{t:.6f},{value:.9f}")
    header = [
        "# Orekit event reference for tests/data/orekit/iss_events.tle (TLEPropagator)",
        f"# orekit-jpype 13.1.9.1; station {STATION}; "
        f"max check {MAX_CHECK_S} s; threshold {THRESHOLD_S} s",
        "kind,increasing,t_s,value",
    ]
    (OUT / "iss_events.csv").write_text("\n".join(header + rows) + "\n")
    print(f"wrote {len(rows)} events to {OUT / 'iss_events.csv'}")


if __name__ == "__main__":
    main()
