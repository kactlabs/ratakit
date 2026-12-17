"""Build the EGM96 70x70 gravity-field table bundled in src/ratakit/_data.

Run from the repository root:

    python scripts/build_gravity_table.py

Source: EGM96 (Lemoine et al., NASA/TP-1998-206861) from the ICGEM static-model service of the
GFZ Potsdam, https://icgem.gfz-potsdam.de/tom_longtime. The output keeps the ICGEM header,
the fully normalized coefficients up to degree and order 70, and drops the formal errors.
"""

import gzip
import re
import urllib.request
from pathlib import Path

URL = (
    "https://icgem.gfz-potsdam.de/getmodel/gfc/"
    "971b0a3b49a497910aad23cd85e066d4cd9af0aeafe7ce6301a696bed8570be3/EGM96.gfc"
)
OUT = Path(__file__).resolve().parents[1] / "src" / "ratakit" / "_data" / "egm96_70x70.gfc.gz"
MAX_DEGREE = 70
HEADER_KEYS = ("product_type", "modelname", "earth_gravity_constant", "radius", "tide_system")


def main() -> None:
    """Download EGM96, trim it to degree and order 70 and write the gzipped table."""
    with urllib.request.urlopen(URL, timeout=120) as response:  # noqa: S310
        text = response.read().decode("ascii")
    lines = [
        "# EGM96 truncated to degree and order 70; source: ICGEM (GFZ Potsdam), model EGM96",
    ]
    lines += [ln for ln in text.splitlines() if ln.split(" ")[0] in HEADER_KEYS]
    lines += [f"max_degree {MAX_DEGREE}", "norm fully_normalized", "end_of_head"]
    rows = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[0] == "gfc" and int(parts[1]) <= MAX_DEGREE:
            lines.append(f"gfc {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
            rows += 1
    expected = (MAX_DEGREE + 1) * (MAX_DEGREE + 2) // 2 - 1  # (0,0) is the only missing term
    if rows != expected - 1 and rows != expected:
        raise SystemExit(f"expected about {expected} coefficient rows, found {rows}")
    payload = ("\n".join(re.sub(r"\s+", " ", ln) for ln in lines) + "\n").encode("ascii")
    with OUT.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz:
            gz.write(payload)
    print(f"wrote {rows} coefficient rows to {OUT} ({len(payload)} bytes uncompressed)")


if __name__ == "__main__":
    main()
