"""Build the OEM and OPM that Ratakit writes for the Orekit interoperability check.

    python tests/data/generators/ratakit_ccsds_messages.py

writes tests/data/ccsds/ratakit_written.oem and ratakit_written.opm. The validation test builds
the same messages and checks that Ratakit still writes identical text; the Orekit generator
(orekit_ccsds_reference.py) parses the committed files with Orekit's CCSDS parsers.
"""

from pathlib import Path

import numpy as np

from ratakit import AnomalyType, Epoch, EpochArray, Frame, Keplerian, KeplerPropagator, TimeScale
from ratakit.io.ccsds import (
    OdmHeader,
    Oem,
    OemCovariance,
    OemMetadata,
    OemSegment,
    Opm,
    OpmCovariance,
    OpmKeplerian,
    OpmManeuver,
    OpmMetadata,
    OpmSpacecraft,
    write_oem,
    write_opm,
)

OUT = Path(__file__).resolve().parents[1] / "ccsds"
EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
CREATED = Epoch.from_iso("2024-03-02T08:30:00.250")
COVARIANCE = np.array(
    [
        [3.33e2, 4.62e2, -3.07e2, -3.35e-1, -2.21e-1, -3.04e-1],
        [4.62e2, 6.78e2, -4.22e2, -4.69e-1, -2.86e-1, -4.99e-1],
        [-3.07e2, -4.22e2, 3.23e2, 2.48e-1, 1.80e-1, 3.54e-1],
        [-3.35e-1, -4.69e-1, 2.48e-1, 4.30e-4, 2.61e-4, 1.87e-4],
        [-2.21e-1, -2.86e-1, 1.80e-1, 2.61e-4, 1.77e-4, 1.01e-4],
        [-3.04e-1, -4.99e-1, 3.54e-1, 1.87e-4, 1.01e-4, 6.22e-4],
    ]
)


def _orbit() -> Keplerian:
    return Keplerian(6.9e6, 0.0012, 1.7, 0.7, 1.6, 0.3, AnomalyType.MEAN, EPOCH, Frame.GCRF)


def build_oem() -> Oem:
    """Two segments in TAI: GCRF with accelerations and a covariance, then EME2000."""
    prop = KeplerPropagator(_orbit())
    first = prop.propagate(Epoch.range(EPOCH, duration_s=240.0, step_s=60.0))
    r = first.pv[:, :3]
    acceleration = -3.986004415e14 * r / np.linalg.norm(r, axis=1)[:, None] ** 3
    seg1 = OemSegment(
        OemMetadata(
            "RATAKIT TEST SAT",
            "2024-999A",
            "EARTH",
            "GCRF",
            TimeScale.TAI,
            first.epochs[0],
            first.epochs[len(first) - 1],
            comments=("Two-body ephemeris written by Ratakit",),
        ),
        first.epochs,
        first.pv,
        acceleration,
        (OemCovariance(first.epochs[2], COVARIANCE, "RTN", ("Covariance at the middle epoch",)),),
        ("Accelerations are point-mass gravity",),
    )
    later = EpochArray.from_epochs([EPOCH + 3600.0 + 30.0 * k for k in range(4)])
    second = prop.propagate(later, Frame.EME2000)
    seg2 = OemSegment(
        OemMetadata(
            "RATAKIT TEST SAT",
            "2024-999A",
            "EARTH",
            "EME2000",
            TimeScale.TAI,
            later[0] - 30.0,
            later[3] + 30.0,
            useable_start_time=later[0],
            useable_stop_time=later[3],
            interpolation="LAGRANGE",
            interpolation_degree=3,
        ),
        later,
        second.pv,
    )
    header = OdmHeader("3.0", CREATED, "RATAKIT", "RATAKIT-OEM-0001", None, ("Test message",))
    return Oem(header, (seg1, seg2))


def build_opm() -> Opm:
    """An OPM in TOD and TDB with every optional block."""
    state = _orbit().to_state().to_frame(Frame.TOD)
    k = state.to_keplerian(AnomalyType.TRUE)
    keplerian = OpmKeplerian(
        k.a_m, k.e, k.i_rad, k.raan_rad, k.argp_rad, k.anomaly_rad, AnomalyType.TRUE, k.gm_m3s2
    )
    return Opm(
        OdmHeader("3.0", CREATED, "RATAKIT", "RATAKIT-OPM-0001"),
        OpmMetadata("RATAKIT TEST SAT", "2024-999A", "EARTH", "TOD", TimeScale.TDB),
        state.epoch,
        state.pv,
        ("State vector",),
        keplerian,
        OpmSpacecraft(100.0, 2.0, 1.5, 2.5, 2.2),
        OpmCovariance(COVARIANCE, "TNW"),
        (
            OpmManeuver(
                EPOCH + 1800.0, 12.5, -0.75, "RTN", np.array([0.0, 1.25, -0.05]), ("Raise",)
            ),
        ),
        {"OPERATOR": "Kact Labs"},
    )


def main() -> None:
    """Write the two messages."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ratakit_written.oem").write_text(write_oem(build_oem()))
    (OUT / "ratakit_written.opm").write_text(write_opm(build_opm()))
    print(f"wrote {OUT / 'ratakit_written.oem'} and {OUT / 'ratakit_written.opm'}")


if __name__ == "__main__":
    main()
