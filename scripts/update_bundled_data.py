"""Refresh the IERS snapshot bundled in src/ratakit/_data.

Run from the repository root before a release:

    python scripts/update_bundled_data.py

Downloads finals2000A.all and Leap_Second.dat, keeps only rows that carry polar-motion
data and only columns 1-134 (drops the Bulletin B columns), and gzips the EOP file
deterministically.
"""

import gzip
import urllib.request
from pathlib import Path

EOP_URL = "https://datacenter.iers.org/data/9/finals2000A.all"
LEAP_URL = "https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat"
OUT = Path(__file__).resolve().parents[1] / "src" / "ratakit" / "_data"
LAST_COLUMN = 134


def fetch(url: str) -> bytes:
    """Download ``url`` and return its bytes."""
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        body: bytes = response.read()
    return body


def main() -> None:
    """Download, trim and write the bundled data files."""
    OUT.mkdir(parents=True, exist_ok=True)
    eop = fetch(EOP_URL).decode("ascii")
    kept = [line[:LAST_COLUMN].rstrip() for line in eop.splitlines() if line[18:27].strip()]
    payload = ("\n".join(kept) + "\n").encode("ascii")
    with (OUT / "finals2000A.txt.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz:
            gz.write(payload)
    (OUT / "Leap_Second.dat").write_bytes(fetch(LEAP_URL))
    print(f"wrote {len(kept)} EOP rows and Leap_Second.dat to {OUT}")


if __name__ == "__main__":
    main()
