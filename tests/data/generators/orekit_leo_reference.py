"""Generate Orekit reference trajectories for tests/validation/test_numerical_validation.py.

Requires a JDK and the packages in tests/data/generators/requirements.txt (orekit-jpype), and
the Orekit data archive and the EGM96 gravity file (see ``--orekit-data`` and ``--egm96``).
Not run in CI. Tool versions used for the committed fixtures are written in each CSV header.

    python -m venv /tmp/orekit_venv
    /tmp/orekit_venv/bin/pip install -r tests/data/generators/requirements.txt
    /tmp/orekit_venv/bin/python tests/data/generators/orekit_leo_reference.py \
        --orekit-data /tmp/orekit-data.zip --egm96 /tmp/egm/EGM96.gfc

The orekit-data archive is https://gitlab.orekit.org/orekit/orekit-data (``orekit-data-main.zip``);
EGM96.gfc comes from https://icgem.gfz-potsdam.de/tom_longtime. Orekit's DE-440 ephemerides and
its finals2000A EOP file provide the Sun, Moon and Earth orientation.

For each case in tests/data/orekit/leo_scenario.json the script integrates the same spacecraft
with Orekit's DormandPrince853 and writes ``leo_<case>.csv`` with columns
``t_s, x_m, y_m, z_m, vx_mps, vy_mps, vz_mps`` in GCRF.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import orekit_jpype as orekit

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "orekit"


def main() -> None:
    """Run every case of the scenario in Orekit and write the CSV fixtures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--orekit-data", required=True, help="orekit-data zip archive")
    parser.add_argument("--egm96", required=True, help="EGM96.gfc from ICGEM")
    parser.add_argument(
        "--position-tolerance",
        type=float,
        default=1e-8,
        help="Orekit integrator position tolerance in metres (per-step control; default 1e-8)",
    )
    parser.add_argument("--cases", nargs="*", help="only run these cases (default: all)")
    parser.add_argument("--suffix", default="", help="suffix for the output file names")
    args = parser.parse_args()

    orekit.initVM()
    from orekit_jpype.pyhelpers import setup_orekit_data

    setup_orekit_data(filenames=args.orekit_data, from_pip_library=False)

    # Make the EGM96 file visible to Orekit's data providers.
    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler

    gravity_dir = Path(tempfile.mkdtemp(prefix="egm96_"))
    shutil.copy(args.egm96, gravity_dir / "EGM96.gfc")
    DataContext.getDefault().getDataProvidersManager().addProvider(
        DirectoryCrawler(File(str(gravity_dir)))
    )

    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel, ThirdBodyAttraction
    from org.orekit.forces.gravity.potential import GravityFieldFactory, ICGEMFormatReader
    from org.orekit.forces.radiation import (
        IsotropicRadiationSingleCoefficient,
        SolarRadiationPressure,
    )
    from org.orekit.frames import FramesFactory
    from org.orekit.models.earth.atmosphere import HarrisPriester
    from org.orekit.orbits import CartesianOrbit, OrbitType
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import Constants, IERSConventions, PVCoordinates

    scenario = json.loads((OUT / "leo_scenario.json").read_text())
    utc = TimeScalesFactory.getUTC()
    y, mo, d = (int(x) for x in scenario["epoch_utc"][:10].split("-"))
    hh, mm = int(scenario["epoch_utc"][11:13]), int(scenario["epoch_utc"][14:16])
    date0 = AbsoluteDate(y, mo, d, hh, mm, float(scenario["epoch_utc"][17:]), utc)

    gcrf = FramesFactory.getGCRF()
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, itrf
    )
    sun = CelestialBodyFactory.getSun()
    moon = CelestialBodyFactory.getMoon()

    GravityFieldFactory.addPotentialCoefficientsReader(ICGEMFormatReader("EGM96.gfc", False))
    degree, order = scenario["gravity"]["degree"], scenario["gravity"]["order"]
    provider = GravityFieldFactory.getNormalizedProvider(degree, order)
    mu = provider.getMu()

    pv = scenario["pv_m_mps"]
    orbit = CartesianOrbit(
        PVCoordinates(Vector3D(pv[0], pv[1], pv[2]), Vector3D(pv[3], pv[4], pv[5])), gcrf, date0, mu
    )
    sc = scenario["spacecraft"]

    def forces_for(case: str) -> list:
        forces = [HolmesFeatherstoneAttractionModel(itrf, provider)]
        if case in ("gravity_third_body", "full"):
            forces += [ThirdBodyAttraction(sun), ThirdBodyAttraction(moon)]
        if case in ("gravity_drag", "full"):
            forces.append(
                DragForce(HarrisPriester(sun, earth), IsotropicDrag(sc["area_m2"], sc["cd"]))
            )
        if case in ("gravity_srp", "full"):
            forces.append(
                SolarRadiationPressure(
                    sun, earth, IsotropicRadiationSingleCoefficient(sc["area_m2"], sc["cr"])
                )
            )
        return forces

    # Orekit's Sun and Moon (DE-440) on 15-minute nodes, so the tests can run Ratakit's force
    # models with the same ephemerides and validate the physics separately from the analytic
    # ephemerides Ratakit uses by default.
    node_step = 900.0
    eph_lines = [
        "# Orekit DE-440 geocentric Sun and Moon positions, frame=GCRF, units m",
        f"# orekit-jpype 13.1.9.1; epoch {scenario['epoch_utc']} UTC",
        "t_s,sun_x_m,sun_y_m,sun_z_m,moon_x_m,moon_y_m,moon_z_m",
    ]
    for k in range(-4, round(scenario["duration_s"] / node_step) + 5):
        t = k * node_step
        ps = sun.getPosition(date0.shiftedBy(t), gcrf)
        pm = moon.getPosition(date0.shiftedBy(t), gcrf)
        eph_lines.append(
            f"{t:.1f},{ps.getX():.6f},{ps.getY():.6f},{ps.getZ():.6f},"
            f"{pm.getX():.6f},{pm.getY():.6f},{pm.getZ():.6f}"
        )
    (OUT / "leo_ephemerides.csv").write_text("\n".join(eph_lines) + "\n")
    print(f"wrote {OUT / 'leo_ephemerides.csv'}")

    step = scenario["output_step_s"]
    n_steps = round(scenario["duration_s"] / step)
    for case in args.cases or scenario["cases"]:
        tol = NumericalPropagator.tolerances(args.position_tolerance, orbit, OrbitType.CARTESIAN)
        integrator = DormandPrince853Integrator(0.001, 300.0, tol[0], tol[1])
        propagator = NumericalPropagator(integrator)
        propagator.setOrbitType(OrbitType.CARTESIAN)
        propagator.setInitialState(SpacecraftState(orbit, sc["mass_kg"]))
        for force in forces_for(case):
            propagator.addForceModel(force)
        generator = propagator.getEphemerisGenerator()
        propagator.propagate(date0.shiftedBy(float(scenario["duration_s"])))
        ephemeris = generator.getGeneratedEphemeris()
        lines = [
            f"# Orekit reference, case={case}, frame=GCRF, DormandPrince853, "
            f"EGM96 {degree}x{degree}",
            f"# orekit-jpype 13.1.9.1; position tolerance {args.position_tolerance} m; "
            f"epoch {scenario['epoch_utc']} UTC; units m and m/s",
            "t_s,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps",
        ]
        for k in range(n_steps + 1):
            t = k * step
            state = ephemeris.propagate(date0.shiftedBy(t))
            c = state.getPVCoordinates(gcrf)
            p, v = c.getPosition(), c.getVelocity()
            lines.append(
                f"{t:.1f},{p.getX():.9f},{p.getY():.9f},{p.getZ():.9f},"
                f"{v.getX():.12f},{v.getY():.12f},{v.getZ():.12f}"
            )
        (OUT / f"leo_{case}{args.suffix}.csv").write_text("\n".join(lines) + "\n")
        print(f"wrote {OUT / f'leo_{case}{args.suffix}.csv'} ({n_steps + 1} rows)")


if __name__ == "__main__":
    main()
