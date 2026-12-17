"""Fetch the SGP4 verification files used by tests/validation/test_sgp4_validation.py.

Source: Vallado, Crawford, Hujsak and Kelso, "Revisiting Spacetrack Report #3",
AIAA 2006-6753 (supporting code archive published by CelesTrak).

    python tests/data/generators/fetch_sgp4_vectors.py

Writes tests/data/sgp4/SGP4-VER.TLE (the 32 verification element sets) and
tests/data/sgp4/tforverf.out (reference TEME states from the Fortran implementation,
in km and km/s, one block per satellite). Archive: AIAA-2006-6753.zip.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://celestrak.org/publications/AIAA/2006-6753/AIAA-2006-6753.zip"
MEMBERS = {
    "sgp4/cpp/testsgp4/SGP4-VER.TLE": "SGP4-VER.TLE",
    "sgp4/for/tforverf.out": "tforverf.out",
}
OUT = Path(__file__).resolve().parents[1] / "sgp4"


def main() -> None:
    """Download the archive and extract the two verification files."""
    with urllib.request.urlopen(URL, timeout=120) as response:  # noqa: S310
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    OUT.mkdir(parents=True, exist_ok=True)
    for member, name in MEMBERS.items():
        (OUT / name).write_bytes(archive.read(member))
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
