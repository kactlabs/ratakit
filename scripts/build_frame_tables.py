"""Build the coefficient tables bundled in src/ratakit/_data for the frames module.

Run from the repository root:

    python scripts/build_frame_tables.py

Sources
-------
* IERS Conventions (2010), chapter 5, tables 5.2a (X), 5.2b (Y) and 5.2d (s + XY/2):
  IAU 2006 precession / IAU 2000A_R06 nutation series for the CIP coordinates.
  https://iers-conventions.obspm.fr/content/chapter5/additional_info/
* IAU 1980 theory of nutation (Wahr), 106 terms, as tabulated in ERFA ``nut80.c``
  (https://github.com/liberfa/erfa, BSD-3-Clause). Only the numeric table is used.

Outputs
-------
cip_iau2006.txt.gz   rows: ``<X|Y|S> j a_sin a_cos n1..n14`` (microarcseconds)
nutation_iau1980.txt rows: ``nl nlp nf nd nom sp spt ce cet`` (0.1 milliarcsecond)
"""

import gzip
import re
import urllib.request
from pathlib import Path

BASE = "https://iers-conventions.obspm.fr/content/chapter5/additional_info/"
TABLES = {"X": "tab5.2a.txt", "Y": "tab5.2b.txt", "S": "tab5.2d.txt"}
NUT80_URL = "https://raw.githubusercontent.com/liberfa/erfa/master/src/nut80.c"
OUT = Path(__file__).resolve().parents[1] / "src" / "ratakit" / "_data"
EXPECTED_TERMS = {"X": [1306, 253, 36, 4, 1], "Y": [962, 277, 30, 5, 1], "S": [33, 3, 25, 4, 1]}


def fetch(url: str) -> str:
    """Download ``url`` as text."""
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        return str(response.read().decode("utf-8"))


def parse_cip(series: str, text: str) -> list[str]:
    """Parse one IERS table into ``series j as ac n1..n14`` rows, checking term counts."""
    rows: list[str] = []
    j = -1
    counts: dict[int, int] = {}
    for line in text.splitlines():
        header = re.match(r"\s*j\s*=\s*(\d)\s+Number of terms\s*=\s*(\d+)", line)
        if header:
            j = int(header.group(1))
            counts[j] = int(header.group(2))
            continue
        tokens = line.split()
        if j >= 0 and len(tokens) == 17 and tokens[0].isdigit():
            rows.append(f"{series} {j} {tokens[1]} {tokens[2]} " + " ".join(tokens[3:]))
    got = [sum(1 for r in rows if r.split()[1] == str(k)) for k in range(5)]
    if got != EXPECTED_TERMS[series] or [counts[k] for k in range(5)] != got:
        raise SystemExit(f"table {series}: term counts {got} do not match the file header")
    return rows


def parse_nut80(text: str) -> list[str]:
    """Extract the 106 IAU 1980 nutation rows from ``nut80.c``."""
    number = r"\s*(-?\d+(?:\.\d+)?)\s*"
    pattern = re.compile(r"\{" + ",".join([number] * 9) + r"\}")
    rows = [" ".join(m.groups()) for m in pattern.finditer(text)]
    if len(rows) != 106:
        raise SystemExit(f"expected 106 nutation terms, found {len(rows)}")
    return rows


def main() -> None:
    """Download the sources and write the bundled tables."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for series, name in TABLES.items():
        rows += parse_cip(series, fetch(BASE + name))
    payload = ("\n".join(rows) + "\n").encode("ascii")
    with (OUT / "cip_iau2006.txt.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz:
            gz.write(payload)
    nut = "\n".join(parse_nut80(fetch(NUT80_URL))) + "\n"
    (OUT / "nutation_iau1980.txt").write_text(nut, encoding="ascii")
    print(f"wrote {len(rows)} CIP rows and 106 nutation rows to {OUT}")


if __name__ == "__main__":
    main()
