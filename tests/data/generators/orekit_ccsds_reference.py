"""Orekit interoperability references for tests/validation/test_ccsds_validation.py.

Requires a JDK and the packages in tests/data/generators/requirements.txt (orekit-jpype), and the
Orekit data archive (``--orekit-data``). Not run in CI.

    /tmp/orekit_venv/bin/python tests/data/generators/orekit_ccsds_reference.py \
        --orekit-data /tmp/orekit-data.zip

1. Parses tests/data/ccsds/ratakit_written.oem and .opm (written by Ratakit) with Orekit's CCSDS
   parsers and dumps what Orekit read to ratakit_written_by_orekit.json.
2. Parses the CCSDS samples OEMExample5.txt and OPMExample5.txt with Orekit, writes them back with
   Orekit's KVN writers to orekit_written.oem and .opm, and dumps Orekit's values of those
   messages to orekit_written.json.

Times are seconds since J2000 (2000-01-01T12:00:00 TT); all values are SI.
"""

import argparse
import json
from pathlib import Path

import orekit_jpype as orekit

DATA = Path(__file__).resolve().parents[1] / "ccsds"


def main() -> None:
    """Run the Orekit parsers and writers and write the JSON references."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--orekit-data", required=True, help="orekit-data zip archive")
    args = parser.parse_args()

    orekit.initVM()
    from orekit_jpype.pyhelpers import setup_orekit_data

    setup_orekit_data(filenames=args.orekit_data, from_pip_library=False)

    from java.io import File
    from java.lang import StringBuilder
    from org.orekit.data import DataSource
    from org.orekit.files.ccsds.ndm import ParserBuilder, WriterBuilder
    from org.orekit.files.ccsds.utils.generation import KvnGenerator
    from org.orekit.time import AbsoluteDate
    from org.orekit.utils import Constants

    def t(date) -> float:  # noqa: ANN001
        return float(date.durationFrom(AbsoluteDate.J2000_EPOCH))

    def vec(v) -> list[float]:  # noqa: ANN001
        return [float(v.getX()), float(v.getY()), float(v.getZ())]

    def matrix(m) -> list[list[float]]:  # noqa: ANN001
        return [[float(m.getEntry(i, j)) for j in range(6)] for i in range(6)]

    def dump_oem(oem) -> dict:  # noqa: ANN001
        segments = []
        for seg in oem.getSegments():
            meta = seg.getMetadata()
            lines = []
            for pv in seg.getData().getEphemeridesDataLines():
                lines.append([t(pv.getDate()), *vec(pv.getPosition()), *vec(pv.getVelocity()),
                              *vec(pv.getAcceleration())])  # fmt: skip
            covariances = [
                {"t": t(c.getEpoch()), "matrix": matrix(c.getCovarianceMatrix())}
                for c in seg.getData().getCovarianceMatrices()
            ]
            segments.append(
                {
                    "frame": str(meta.getReferenceFrame().getName()),
                    "center": str(meta.getCenter().getName()),
                    "time_system": str(meta.getTimeSystem().name()),
                    "start": t(meta.getStartTime()),
                    "stop": t(meta.getStopTime()),
                    "lines": lines,
                    "covariances": covariances,
                }
            )
        return {"originator": str(oem.getHeader().getOriginator()), "segments": segments}

    def dump_opm(opm) -> dict:  # noqa: ANN001
        data = opm.getData()
        sv = data.getStateVectorBlock().toTimeStampedPVCoordinates()
        out = {
            "epoch": t(sv.getDate()),
            "pv": vec(sv.getPosition()) + vec(sv.getVelocity()),
            "frame": str(opm.getMetadata().getReferenceFrame().getName()),
            "time_system": str(opm.getMetadata().getTimeSystem().name()),
        }
        kep = data.getKeplerianElementsBlock()
        if kep is not None:
            out["keplerian"] = {
                "a": float(kep.getA()), "e": float(kep.getE()), "i": float(kep.getI()),
                "raan": float(kep.getRaan()), "argp": float(kep.getPa()),
                "anomaly": float(kep.getAnomaly()), "type": str(kep.getAnomalyType().name()),
                "gm": float(kep.getMu()),
            }  # fmt: skip
        sc = data.getSpacecraftParametersBlock()
        if sc is not None:
            out["spacecraft"] = [
                float(sc.getMass()),
                float(sc.getSolarRadArea()),
                float(sc.getSolarRadCoeff()),
                float(sc.getDragArea()),
                float(sc.getDragCoeff()),
            ]
        cov = data.getCovarianceBlock()
        if cov is not None:
            out["covariance"] = matrix(cov.getCovarianceMatrix())
        out["maneuvers"] = [
            {
                "t": t(m.getEpochIgnition()),
                "duration": float(m.getDuration()),
                "delta_mass": float(m.getDeltaMass()),
                "frame": str(m.getReferenceFrame().getName()),
                "dv": vec(m.getDV()),
            }
            for m in data.getManeuvers()
        ]
        user = data.getUserDefinedBlock()
        out["user_defined"] = (
            {str(k): str(v) for k, v in dict(user.getParameters()).items()} if user else {}
        )
        return out

    oem_parser = ParserBuilder().buildOemParser()
    opm_parser = ParserBuilder().buildOpmParser()
    ours = {
        "oem": dump_oem(
            oem_parser.parseMessage(DataSource(File(str(DATA / "ratakit_written.oem"))))
        ),
        "opm": dump_opm(
            opm_parser.parseMessage(DataSource(File(str(DATA / "ratakit_written.opm"))))
        ),
    }
    (DATA / "ratakit_written_by_orekit.json").write_text(json.dumps(ours, indent=1))

    def write(writer, message, name: str) -> str:  # noqa: ANN001
        buffer = StringBuilder()
        generator = KvnGenerator(buffer, 25, name, Constants.JULIAN_DAY, 0)
        writer.writeMessage(generator, message)
        generator.close()
        return str(buffer.toString())

    oem = oem_parser.parseMessage(DataSource(File(str(DATA / "OEMExample5.txt"))))
    opm = opm_parser.parseMessage(DataSource(File(str(DATA / "OPMExample5.txt"))))
    (DATA / "orekit_written.oem").write_text(
        write(WriterBuilder().buildOemWriter(), oem, "orekit.oem")
    )
    (DATA / "orekit_written.opm").write_text(
        write(WriterBuilder().buildOpmWriter(), opm, "orekit.opm")
    )
    theirs = {
        "oem": dump_oem(
            oem_parser.parseMessage(DataSource(File(str(DATA / "orekit_written.oem"))))
        ),
        "opm": dump_opm(
            opm_parser.parseMessage(DataSource(File(str(DATA / "orekit_written.opm"))))
        ),
    }
    (DATA / "orekit_written.json").write_text(json.dumps(theirs, indent=1))
    print("wrote ratakit_written_by_orekit.json, orekit_written.oem/.opm/.json")


if __name__ == "__main__":
    main()
