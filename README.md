# ratakit

Orekit-grade flight dynamics, native to Python. No JVM.

**Status:** pre-alpha. v0.1 is under development.

## Time (available now)

```python
from ratakit import Epoch, TimeScale

leap = Epoch.from_iso("2016-12-31T23:59:60")      # UTC leap second
leap.to_iso(TimeScale.TAI)                        # '2017-01-01T00:00:36.000000000'
(Epoch.from_iso("2017-01-01") - leap).total_seconds()   # 1.0
times = Epoch.range(leap, duration_s=3600, step_s=60)   # EpochArray
```

Epochs are stored as TAI (days since J2000, seconds of day). UTC needs the leap-second
table, which covers 1972-01-01 up to 2027-06-28. Dates outside it raise `TimeError`
unless you pass `allow_extrapolation=True` (past the end only).

## Data (leap seconds and Earth orientation)

Ratakit bundles IERS `finals2000A` (1973-01-02 to about one year ahead) and
`Leap_Second.dat`, so everything works offline.

```python
import ratakit

ratakit.data.update()                     # download current IERS files into the user cache
ctx = ratakit.get_data_context()          # cache if present, else the bundled snapshot
ctx.eop_at(58849.5).ut1_minus_utc_s       # Lagrange interpolation (4 points by default)
ratakit.set_data_context(ratakit.DataContext.from_files(eop_path, leap_path))
```

EOP requested after the last tabulated day returns the last row and emits a
`RatakitWarning`. The bundled snapshot is refreshed with `python scripts/update_bundled_data.py`.

## Development

    pip install -r requirements.txt
    ruff check . && ruff format --check . && mypy && pytest

Licensed under MIT OR Apache-2.0.
