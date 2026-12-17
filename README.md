# ratakit

Orekit-grade flight dynamics, native to Python. No JVM.

*Rata* means "orbit" in Finnish.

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

## Frames and geodesy

```python
import numpy as np
from ratakit import Epoch, Frame, Geodetic, LocalFrame, transform_states
from ratakit.frames import to_local

epoch = Epoch.from_iso("2024-03-01T12:00:00")
teme = np.array([7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0])          # m, m/s (e.g. SGP4 output)
gcrf = transform_states(teme, epoch, Frame.TEME, Frame.GCRF)
itrf = transform_states(gcrf, epoch, Frame.GCRF, Frame.ITRF)   # IAU 2006/2000A + EOP
Geodetic.from_itrf(itrf[:3]).lat_deg                           # WGS84 geodetic latitude
to_local(LocalFrame.RTN, teme, teme + [10.0, 0, 0, 0, 0, 0])   # state relative to a reference
```

Frames: `GCRF`, `EME2000`, `ITRF`, `TEME`, `TOD`, `MOD`, plus local `RTN`/`QSW`, `TNW`, `LVLH`.
States are `(6,)` or `(N, 6)` in metres and m/s, and velocities include the frame-rotation
terms. `GCRF`/`ITRF` use the CIO-based IAU 2006/2000A model; `TOD`, `MOD` and `TEME` use the
classical IAU 1976/1980 theory, as SGP4 does. Pass an `EpochArray` to transform many epochs
in one vectorized call. Local frames use the two-body angular velocity, so velocities relative
to a perturbed reference are approximate.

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
