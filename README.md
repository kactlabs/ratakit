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

## Development

    pip install -r requirements.txt
    ruff check . && ruff format --check . && mypy && pytest

Licensed under MIT OR Apache-2.0.
