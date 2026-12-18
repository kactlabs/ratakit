"""Fetch the CCSDS sample messages used by tests/validation/test_ccsds_validation.py.

The files are the example Orbit Data Messages of CCSDS 502.0-B-3 as distributed with Orekit's
test resources (https://github.com/CS-SI/Orekit, Apache-2.0, directory
src/test/resources/ccsds/odm). Orekit modified some of them to exercise edge cases (aliases such
as J2000, leading zeros, repeated epochs, mixed acceleration columns).

    python tests/data/generators/fetch_ccsds_samples.py
"""

import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/CS-SI/Orekit/develop/src/test/resources/ccsds/odm/"
FILES = [
    "oem/OEMExample1.txt",
    "oem/OEMExample2.txt",
    "oem/OEMExample3.txt",
    "oem/OEMExample5.txt",
    "opm/OPMExample1.txt",
    "opm/OPMExample2.txt",
    "opm/OPMExample3.txt",
    "opm/OPMExample5.txt",
]
OUT = Path(__file__).resolve().parents[1] / "ccsds"


def main() -> None:
    """Download the sample files into tests/data/ccsds."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        with urllib.request.urlopen(BASE + name, timeout=60) as response:  # noqa: S310
            (OUT / Path(name).name).write_bytes(response.read())
        print(f"wrote {OUT / Path(name).name}")


if __name__ == "__main__":
    main()
