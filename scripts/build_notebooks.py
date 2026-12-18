"""Build and execute the example notebooks in notebooks/.

    python scripts/build_notebooks.py

Each notebook is defined below as a list of Markdown and code cells, written with nbformat and
executed with nbclient so that the committed notebooks contain their outputs and figures.
"""

import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parents[1] / "notebooks"

ISS_TLE = """ISS = Tle.from_lines(
    "1 25544U 98067A   26351.51417285  .00004360  00000+0  84590-4 0  9992",
    "2 25544  51.6314 112.7510 0006962 138.7436 221.4080 15.49907948600171",
    name="ISS (ZARYA)",
)"""

M = new_markdown_cell
C = new_code_cell

NOTEBOOKS: dict[str, list[nbformat.NotebookNode]] = {}

NOTEBOOKS["01_quickstart"] = [
    M(
        "# Quickstart\n\n"
        "A tour of the main objects: epochs and time scales, orbits, frames, and the three "
        "propagators. Everything is in SI units (metres, seconds, radians)."
    ),
    C("import numpy as np\n\nimport ratakit as rk\n\nrk.__version__"),
    M(
        "## Epochs and time scales\n\n"
        "An `Epoch` is an instant. It is created from an ISO string in any supported time scale "
        "(UTC by default) and printed in any scale. Leap seconds are handled."
    ),
    C(
        'epoch = rk.Epoch.from_iso("2024-03-01T12:00:00")\n'
        "for scale in rk.TimeScale:\n"
        '    print(f"{scale.value:4s} {epoch.to_iso(scale, digits=6)}")\n'
        "\n"
        'leap = rk.Epoch.from_iso("2016-12-31T23:59:60")\n'
        'print("seconds from the leap second to midnight:", (rk.Epoch.from_iso("2017-01-01") - leap).total_seconds())'
    ),
    M("## An orbit from Keplerian elements"),
    C(
        "orbit = rk.Keplerian.from_km_deg(6900.0, 0.001, 97.5, 40.0, 90.0, 0.0, epoch=epoch)\n"
        "state = orbit.to_state()\n"
        'print("period [min]:", round(orbit.period_s / 60, 2))\n'
        'print("GCRF position [km]:", np.round(state.position_m / 1e3, 3))'
    ),
    M(
        "## Frames and geodetic coordinates\n\n"
        "`transform_states` converts between frames, including the velocity terms due to the "
        "rotation of the frame. ITRF uses the IAU 2006/2000A model with the bundled EOP data."
    ),
    C(
        "itrf = state.to_frame(rk.Frame.ITRF)\n"
        "where = rk.Geodetic.from_itrf(itrf.position_m)\n"
        'print(f"lat {where.lat_deg:.4f} deg, lon {where.lon_deg:.4f} deg, height {where.h_m / 1e3:.3f} km")'
    ),
    M(
        "## Propagation\n\n"
        "Every propagator has `propagate(epoch_or_epochs, frame=None)`. An `EpochArray` gives a "
        "`StateArray` in one vectorized call."
    ),
    C(
        "epochs = rk.Epoch.range(epoch, duration_s=3 * orbit.period_s, step_s=60.0)\n"
        "kepler = rk.KeplerPropagator(orbit).propagate(epochs)\n"
        "numerical = rk.NumericalPropagator(state, [rk.HarmonicGravity(8, 8)]).propagate(epochs)\n"
        "difference_km = np.linalg.norm(numerical.pv[:, :3] - kepler.pv[:, :3], axis=1) / 1e3\n"
        'print(f"{len(epochs)} epochs; Earth oblateness moves the orbit {difference_km[-1]:.1f} km from the two-body solution after 3 orbits")'
    ),
    C(
        "import matplotlib.pyplot as plt\n\n"
        "hours = epochs.seconds_since(epoch) / 3600\n"
        "plt.plot(hours, difference_km)\n"
        'plt.xlabel("hours")\n'
        'plt.ylabel("numerical (8x8 gravity) - Keplerian [km]")\n'
        'plt.title("Effect of the gravity field over three orbits")\n'
        "plt.show()"
    ),
]

NOTEBOOKS["02_tle_passes"] = [
    M(
        "# TLE passes over a ground station\n\n"
        "Propagate a TLE with SGP4 and predict the passes over a station with an elevation mask."
    ),
    C(
        "import numpy as np\n\nfrom ratakit import (\n    ElevationMask, GroundStation, Sgp4Propagator, Tle, find_passes, passes_to_array,\n)\n\n"
        + ISS_TLE
        + "\nprint(ISS.name, ISS.epoch.to_iso(digits=3))"
    ),
    M(
        "The station has a mask that is higher toward the north-west, for example because of "
        "a building; it is interpolated linearly in azimuth."
    ),
    C(
        "mask = ElevationMask.table([0, 90, 180, 270, 315], [10, 5, 5, 10, 20])\n"
        'station = GroundStation("Toronto", lat_deg=43.65, lon_deg=-79.38, alt_m=76.0, mask=mask)\n'
        "sat = Sgp4Propagator(ISS)\n"
        "passes = find_passes(sat, station, ISS.epoch, ISS.epoch + 3 * 86400.0)\n"
        'print(f"{len(passes)} passes in 3 days")\n'
        "for p in passes[:6]:\n"
        '    print(f"{p.aos.to_iso(digits=0)}  {p.duration_s / 60:5.1f} min  max elevation {p.max_elevation_deg:5.1f} deg")'
    ),
    M(
        "The passes also convert to a structured NumPy array, for example for a table or a CSV file."
    ),
    C("table = passes_to_array(passes)\ntable[:4]"),
    M("## Sky track of the highest pass"),
    C(
        "import matplotlib.pyplot as plt\n"
        "from ratakit import EpochArray\n\n"
        "best = max(passes, key=lambda p: p.max_elevation_rad)\n"
        "offsets = np.linspace(0.0, best.duration_s, 200)\n"
        "track = EpochArray(np.full(offsets.shape, best.aos.days), best.aos.seconds + offsets)\n"
        "angles = station.look_angles(sat.propagate(track))\n"
        'ax = plt.subplot(projection="polar")\n'
        'ax.set_theta_zero_location("N")\n'
        "ax.set_theta_direction(-1)\n"
        "ax.plot(angles.azimuth_rad, 90 - np.degrees(angles.elevation_rad))\n"
        "ax.set_rlim(0, 90)\n"
        'ax.set_title(f"Pass of {best.aos.to_iso(digits=0)}, max {best.max_elevation_deg:.1f} deg")\n'
        "plt.show()\n"
        'print(f"range at TCA: {np.min(angles.range_m) / 1e3:.0f} km")'
    ),
]

NOTEBOOKS["03_eclipses"] = [
    M(
        "# Eclipses\n\n"
        "Find when the satellite enters and leaves the Earth's shadow. The shadow is the cone of "
        "the WGS84 ellipsoid lit by the Sun's disc: the umbra is full shadow and the penumbra "
        "partial."
    ),
    C(
        "import numpy as np\n\nfrom ratakit import EclipseDetector, Sgp4Propagator, Tle, find_events\n\n"
        + ISS_TLE
    ),
    C(
        "sat = Sgp4Propagator(ISS)\n"
        "start, end = ISS.epoch, ISS.epoch + 7 * 86400.0\n"
        'events = find_events(sat, [EclipseDetector("umbra"), EclipseDetector("penumbra")], start, end)\n'
        "for e in events[:8]:\n"
        "    print(e.epoch.to_iso(digits=1), e.label)"
    ),
    M("Pair each umbra entry with the following exit to get the eclipse durations."),
    C(
        'umbra = [e for e in events if e.label.startswith("umbra")]\n'
        "if umbra[0].increasing:  # the TLE epoch is in shadow: start with the first entry\n"
        "    umbra = umbra[1:]\n"
        "pairs = list(zip(umbra[0::2], umbra[1::2], strict=False))  # a last entry may have no exit\n"
        "durations = np.array([(exit_.epoch - entry.epoch).total_seconds() / 60 for entry, exit_ in pairs])\n"
        'print(f"{len(pairs)} eclipses, {durations.min():.1f} to {durations.max():.1f} min")'
    ),
    C(
        "import matplotlib.pyplot as plt\n\n"
        "days = np.array([(entry.epoch - start).total_seconds() / 86400 for entry, _ in pairs])\n"
        'plt.plot(days, durations, ".")\n'
        'plt.xlabel("days from the TLE epoch")\n'
        'plt.ylabel("umbra duration [min]")\n'
        'plt.title("ISS eclipse durations")\n'
        "plt.show()"
    ),
]

NOTEBOOKS["04_numerical_propagation"] = [
    M(
        "# Numerical propagation\n\n"
        "Build a force model, compare its parts, and stop when the satellite decays. The "
        "integrator is DOP853 from SciPy; output epochs come from its dense output."
    ),
    C(
        "import numpy as np\n\n"
        "from ratakit import (\n"
        "    AnomalyType, Drag, Epoch, Frame, HarmonicGravity, Keplerian, NumericalPropagator,\n"
        "    PointMassGravity, SolarRadiationPressure, ThirdBody,\n"
        ")\n\n"
        'epoch = Epoch.from_iso("2024-03-01T12:00:00")\n'
        "state = Keplerian.from_km_deg(6900.0, 0.001, 97.5, 40.0, 90.0, 0.0, epoch=epoch).to_state()\n"
        "epochs = Epoch.range(epoch, duration_s=86400.0, step_s=300.0)"
    ),
    M("## Contribution of each force over one day"),
    C(
        "spacecraft = dict(area_m2=2.0, mass_kg=100.0)\n"
        "full = [\n"
        "    HarmonicGravity(20, 20),\n"
        "    Drag(cd=2.2, **spacecraft),\n"
        "    SolarRadiationPressure(cr=1.5, **spacecraft),\n"
        '    ThirdBody("sun"),\n'
        '    ThirdBody("moon"),\n'
        "]\n"
        "reference = NumericalPropagator(state, full).propagate(epochs).pv[:, :3]\n"
        'labels = ["20x20 gravity", "drag", "radiation pressure", "Sun", "Moon"]\n'
        "effect = {}\n"
        "for k, label in enumerate(labels):\n"
        "    # Remove force k; for the gravity field keep the central point mass.\n"
        "    replacement = [PointMassGravity()] if k == 0 else []\n"
        "    without = full[:k] + replacement + full[k + 1 :]\n"
        "    pv = NumericalPropagator(state, without).propagate(epochs).pv[:, :3]\n"
        "    effect[label] = np.linalg.norm(pv - reference, axis=1)\n"
        '    print(f"{label:20s} {effect[label][-1]:12.1f} m after one day")'
    ),
    C(
        "import matplotlib.pyplot as plt\n\n"
        "hours = epochs.seconds_since(epoch) / 3600\n"
        "for label, values in effect.items():\n"
        "    plt.semilogy(hours[1:], values[1:], label=label)\n"
        'plt.xlabel("hours")\n'
        'plt.ylabel("position change when the force is removed [m]")\n'
        "plt.legend()\n"
        "plt.show()"
    ),
    M(
        "## Re-entry\n\n"
        "`run()` stops at the stop altitude (100 km by default) and returns the states reached and "
        "the reason, while `propagate()` would raise."
    ),
    C(
        "low = Keplerian.from_km_deg(6378.137 + 180.0, 0.0, 51.6, 0.0, 0.0, 0.0, epoch=epoch, anomaly_type=AnomalyType.TRUE)\n"
        "decaying = NumericalPropagator(low.to_state(), [HarmonicGravity(4, 4), Drag(area_m2=10.0, cd=2.2, mass_kg=5.0)])\n"
        "result = decaying.run(Epoch.range(epoch, duration_s=2 * 86400.0, step_s=60.0))\n"
        "print(result.stopped_early, result.stop_reason, result.stop_epoch.to_iso(digits=0))\n"
        "altitude_km = (np.linalg.norm(result.states.pv[:, :3], axis=1) - 6378137.0) / 1e3\n"
        'print(f"{len(result.states)} states before the stop; last radius-based altitude {altitude_km[-1]:.0f} km")'
    ),
    M(
        "## Dense ephemeris\n\n"
        "`ephemeris(start, end)` integrates once; later queries cost a polynomial evaluation. The "
        "event search uses it automatically."
    ),
    C(
        "eph = NumericalPropagator(state, full).ephemeris(epoch, epoch + 86400.0)\n"
        "eph.propagate(epoch + 12345.6, Frame.ITRF).position_m"
    ),
]

NOTEBOOKS["05_ccsds_export"] = [
    M(
        "# CCSDS and CSV export\n\n"
        "Write an ephemeris as a CCSDS OEM, a state as an OPM, and states as CSV. Messages are KVN "
        "text (CCSDS 502.0-B-3)."
    ),
    C(
        "import tempfile\nfrom pathlib import Path\n\n"
        "from ratakit import (\n"
        "    Epoch, KeplerPropagator, Keplerian, Oem, Opm, TimeScale, read_oem, read_opm, write_csv,\n"
        "    write_oem, write_opm,\n"
        ")\n"
        "from ratakit.io.ccsds import OpmSpacecraft\n\n"
        'epoch = Epoch.from_iso("2024-03-01T12:00:00")\n'
        "orbit = Keplerian.from_km_deg(6900.0, 0.001, 97.5, 40.0, 90.0, 0.0, epoch=epoch)\n"
        "states = KeplerPropagator(orbit).propagate(Epoch.range(epoch, duration_s=600.0, step_s=60.0))"
    ),
    M("## OEM"),
    C(
        'oem = Oem.from_states(states, "MYSAT", "2024-001A", "KACT", interpolation="HERMITE", interpolation_degree=5)\n'
        "text = write_oem(oem)\n"
        'print("\\n".join(text.splitlines()[:20]))'
    ),
    C(
        "segment = read_oem(text).segments[0]\n"
        "back = segment.to_states()\n"
        'print(segment.metadata.ref_frame, len(back), "states")\n'
        'print("largest difference [m]:", abs(back.pv[:, :3] - states.pv[:, :3]).max())'
    ),
    M("Epochs can be written in another time system, and the number of digits is configurable."),
    C(
        'tdb = Oem.from_states(states, "MYSAT", "2024-001A", "KACT", time_system=TimeScale.TDB)\n'
        "print(write_oem(tdb, position_digits=3, velocity_digits=6).splitlines()[14])"
    ),
    M("## OPM"),
    C(
        'opm = Opm.from_state(states[0], "MYSAT", "2024-001A", "KACT", spacecraft=OpmSpacecraft(mass_kg=100.0, drag_area_m2=2.0, drag_coeff=2.2))\n'
        "print(write_opm(opm))\n"
        "read_opm(write_opm(opm)).to_state().position_m"
    ),
    M("## CSV"),
    C(
        'path = Path(tempfile.mkdtemp()) / "states.csv"\n'
        "csv_text = write_csv(states, path)\n"
        'print("\\n".join(csv_text.splitlines()[:6]))'
    ),
]

NOTEBOOKS["06_migrating_from_orekit_jpype"] = [
    M(
        "# Migrating from orekit_jpype\n\n"
        "Ratakit covers the parts of Orekit that most Python users need, with a Python-style API and "
        "no JVM. This notebook maps Orekit concepts to Ratakit and shows equivalent code. The Orekit "
        "snippets are not executed here; they use orekit-jpype 13.\n\n"
        "| Orekit | Ratakit |\n"
        "|---|---|\n"
        '| `AbsoluteDate(2024, 3, 1, 12, 0, 0.0, utc)` | `Epoch.from_iso("2024-03-01T12:00:00")` |\n'
        "| `TimeScalesFactory.getTAI()` | `TimeScale.TAI` |\n"
        "| `FramesFactory.getGCRF()`, `getITRF(IERS_2010, True)` | `Frame.GCRF`, `Frame.ITRF` |\n"
        "| `PVCoordinates`, `CartesianOrbit` | `State` (numpy `pv`, frame, epoch, GM) |\n"
        "| `KeplerianOrbit` | `Keplerian` |\n"
        "| `TLE`, `TLEPropagator.selectExtrapolator` | `Tle.from_lines`, `Sgp4Propagator` |\n"
        "| `KeplerianPropagator` | `KeplerPropagator` |\n"
        "| `NumericalPropagator` + `addForceModel` | `NumericalPropagator(state, forces)` |\n"
        "| `HolmesFeatherstoneAttractionModel` | `HarmonicGravity(degree, order)` |\n"
        "| `DragForce(HarrisPriester(...), IsotropicDrag(...))` | `Drag(area_m2, cd, mass_kg)` |\n"
        "| `SolarRadiationPressure` | `SolarRadiationPressure(area_m2, cr, mass_kg)` |\n"
        '| `ThirdBodyAttraction(CelestialBodyFactory.getSun())` | `ThirdBody("sun")` |\n'
        "| `TopocentricFrame`, `ElevationDetector`, `EventsLogger` | `GroundStation`, `find_passes`, `find_events` |\n"
        "| `ParserBuilder().buildOemParser()` | `read_oem` |\n\n"
        "Both libraries use SI units. Ratakit's states are NumPy arrays, and many epochs are "
        "processed in one call instead of a loop over Java objects."
    ),
    M(
        "## Dates and frames\n\n"
        "Orekit:\n\n"
        "```python\n"
        "utc = TimeScalesFactory.getUTC()\n"
        "date = AbsoluteDate(2024, 3, 1, 12, 0, 0.0, utc)\n"
        "itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)\n"
        "pv_itrf = FramesFactory.getGCRF().getTransformTo(itrf, date).transformPVCoordinates(pv)\n"
        "```\n\n"
        "Ratakit:"
    ),
    C(
        "import numpy as np\n\n"
        "from ratakit import Epoch, Frame, transform_states\n\n"
        'date = Epoch.from_iso("2024-03-01T12:00:00")\n'
        "pv = np.array([6.9e6, 0.0, 0.0, 0.0, 7.6e3, 0.0])\n"
        "transform_states(pv, date, Frame.GCRF, Frame.ITRF)"
    ),
    M("Many epochs at once (Orekit needs a loop):"),
    C(
        "epochs = Epoch.range(date, duration_s=86400.0, step_s=1.0)\n"
        "states = np.tile(pv, (len(epochs), 1))\n"
        "transform_states(states, epochs, Frame.GCRF, Frame.ITRF).shape"
    ),
    M(
        "## TLE propagation\n\n"
        "Orekit:\n\n"
        "```python\n"
        "tle = TLE(line1, line2)\n"
        "propagator = TLEPropagator.selectExtrapolator(tle)\n"
        "state = propagator.propagate(tle.getDate().shiftedBy(600.0))\n"
        "pv = state.getPVCoordinates(FramesFactory.getGCRF())\n"
        "```\n\n"
        "Ratakit:"
    ),
    C(
        "from ratakit import Sgp4Propagator, Tle\n\n" + ISS_TLE + "\n"
        "Sgp4Propagator(ISS).propagate(ISS.epoch + 600.0, Frame.GCRF).pv"
    ),
    M(
        "## Numerical propagation\n\n"
        "Orekit:\n\n"
        "```python\n"
        "integrator = DormandPrince853Integrator(0.001, 300.0, *NumericalPropagator.tolerances(1e-3, orbit, OrbitType.CARTESIAN))\n"
        "propagator = NumericalPropagator(integrator)\n"
        "propagator.setInitialState(SpacecraftState(orbit, 100.0))\n"
        "provider = GravityFieldFactory.getNormalizedProvider(20, 20)\n"
        "propagator.addForceModel(HolmesFeatherstoneAttractionModel(itrf, provider))\n"
        "propagator.addForceModel(DragForce(HarrisPriester(sun, earth), IsotropicDrag(2.0, 2.2)))\n"
        "final = propagator.propagate(date.shiftedBy(86400.0))\n"
        "```\n\n"
        "Ratakit:"
    ),
    C(
        "from ratakit import Drag, HarmonicGravity, Keplerian, NumericalPropagator\n\n"
        "orbit = Keplerian.from_km_deg(6900.0, 0.001, 97.5, 40.0, 90.0, 0.0, epoch=date)\n"
        "propagator = NumericalPropagator(\n"
        "    orbit.to_state(), [HarmonicGravity(20, 20), Drag(area_m2=2.0, cd=2.2, mass_kg=100.0)]\n"
        ")\n"
        "propagator.propagate(date + 86400.0).position_m"
    ),
    M(
        "## Ground-station passes\n\n"
        "Orekit:\n\n"
        "```python\n"
        'topo = TopocentricFrame(earth, GeodeticPoint(radians(43.65), radians(-79.38), 76.0), "station")\n'
        "detector = ElevationDetector(topo).withConstantElevation(radians(10.0)).withHandler(ContinueOnEvent())\n"
        "logger = EventsLogger()\n"
        "propagator.addEventDetector(logger.monitorDetector(detector))\n"
        "propagator.propagate(start, end)\n"
        "events = logger.getLoggedEvents()\n"
        "```\n\n"
        "Ratakit returns the passes directly, with TCA and maximum elevation:"
    ),
    C(
        "from ratakit import ElevationMask, GroundStation, find_passes\n\n"
        'station = GroundStation("Toronto", 43.65, -79.38, 76.0, ElevationMask.constant(10.0))\n'
        "passes = find_passes(Sgp4Propagator(ISS), station, ISS.epoch, ISS.epoch + 86400.0)\n"
        "[(p.aos.to_iso(digits=0), round(p.max_elevation_deg, 1)) for p in passes]"
    ),
    M(
        "## How close are the results?\n\n"
        "The validation suite compares Ratakit with Orekit 13 on the same inputs: pass times agree "
        "to about 0.5 ms, a 7-day numerical LEO propagation with the full force model to 0.8 m when "
        "both use the same Sun and Moon positions, and CCSDS messages are read and written with "
        "identical values. See `VALIDATION.md` for every check.\n\n"
        "Differences to keep in mind: Ratakit's Sun and Moon come from analytic series (DE440 is "
        "planned), drag uses Harris-Priester or an exponential atmosphere, and orbit determination "
        "is not available yet (planned for v0.2)."
    ),
]


def main() -> None:
    """Write and execute every notebook."""
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        nb.metadata["language_info"] = {"name": "python"}
        NotebookClient(
            nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(OUT)}}
        ).execute()
        nbformat.write(nb, OUT / f"{name}.ipynb")
        print(f"wrote {OUT / name}.ipynb")
    # Keep the committed notebooks lint-clean and formatted like the rest of the code.
    subprocess.run([sys.executable, "-m", "ruff", "check", "--fix", "-q", str(OUT)], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "format", "-q", str(OUT)], check=True)


if __name__ == "__main__":
    main()
