# Ratakit

[![PyPI](https://img.shields.io/pypi/v/ratakit)](https://pypi.org/project/ratakit/)
[![Python](https://img.shields.io/pypi/pyversions/ratakit)](https://pypi.org/project/ratakit/)
[![License](<https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue>)](#licence)
[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue)](https://deepwiki.com/kactlabs/ratakit)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/kactlabs/ratakit)

**Orekit-grade flight dynamics, native to Python. No JVM.**

*Rata* means "orbit" in Finnish.

Ratakit is an open-source, pure-Python flight-dynamics library for satellites: time scales,
Earth orientation data, reference frames, orbit elements, TLE/SGP4, Keplerian and numerical
propagation, ground-station passes and eclipses, and CCSDS OEM/OPM files, with NumPy batch APIs.
It aims to give Python teams the capabilities of [Orekit](https://www.orekit.org/) (Java)
without running a JVM inside Python through `orekit_jpype`, and with a Python-style API
instead of a Java one.

## Install

```
pip install ratakit
```

Requires Python 3.10 or newer. The dependencies are NumPy, SciPy, `sgp4` and `platformdirs`.

## Why Ratakit

- **Pure Python.** `pip install ratakit` installs a `py3-none-any` wheel on Linux, macOS and
  Windows for Python 3.10 and newer. No compiler, no JVM, no conda.
- **Pythonic.** snake_case names, NumPy arrays in and out, units in argument names
  (`altitude_m`, `inc_deg`), full type hints and a `py.typed` marker.
- **Batch first.** Vectorized calls instead of Python loops: for example 100,000 GCRF to ITRF
  transforms take about 0.1 s, and 1,000 TLEs over a day at one-minute steps take 0.3 s.
- **Checked against references.** Each physics module is validated against Orekit 13, SOFA/ERFA,
  IERS data and published examples with stated tolerances; see [VALIDATION.md](https://github.com/kactlabs/ratakit/blob/main/VALIDATION.md).
- **Replaceable internals.** The public API wraps private NumPy kernels in `ratakit._impl`,
  so a Rust core can replace them later without changing user code.

## Status

Ratakit 0.1 is an alpha release: every area below is implemented and validated, and the
public API may still change before 1.0.

| Area                                                                         | State           |
| ---------------------------------------------------------------------------- | --------------- |
| Time scales and epochs (UTC, TAI, TT, TDB, GPS, leap seconds)                | available       |
| Earth orientation data (bundled IERS snapshot, updatable)                    | available       |
| Reference frames (GCRF, EME2000, ITRF, TEME, TOD, MOD, local orbital)        | available       |
| WGS84 geodetic conversions                                                   | available       |
| Orbit representations (Cartesian, Keplerian, equinoctial, circular)          | available       |
| Central bodies and analytic Sun and Moon positions                           | available       |
| TLE parsing and SGP4/SDP4                                                    | available       |
| Keplerian (two-body) propagation, all conic sections                         | available       |
| Numerical propagation (gravity field, drag, SRP, Sun and Moon)               | available       |
| Event detection (passes, eclipses, nodes, apsides)                           | available       |
| CCSDS OEM/OPM and CSV I/O                                                    | available       |

## Documentation

- [Notebooks](https://github.com/kactlabs/ratakit/blob/main/notebooks): quickstart, TLE passes, eclipses, numerical propagation, CCSDS
  export, and migrating from orekit_jpype.
- [VALIDATION.md](https://github.com/kactlabs/ratakit/blob/main/VALIDATION.md): every comparison with its reference, tolerance and
  measured error, generated from the test suite.
- [CHANGELOG.md](https://github.com/kactlabs/ratakit/blob/main/CHANGELOG.md).
- API reference: the docstrings, also as a site built with `mkdocs serve` from the repository.

## Who it is for

- Flight-dynamics engineers at small-satellite and constellation companies who work in Python.
- University CubeSat teams and students.
- Space-situational-awareness and research teams that propagate many objects.
- Data and ML engineers who need orbit tools in notebooks and pipelines.

## Roadmap

- **0.1 (this release):** the items above.
- **0.2:** orbit determination (batch least squares, EKF), measurement models, NRLMSISE-00, JPL DE440.
- **0.3:** manoeuvres, covariance propagation, CDM parsing, collision probability.
- **0.4:** optional Rust acceleration of the private kernels, same public API.
- **1.0:** DSST, attitude, differentiable propagation, stable API guarantee.

## Time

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

## Orbits and bodies

```python
from ratakit import AnomalyType, Epoch, Frame, Keplerian, sun_position

epoch = Epoch.from_iso("2024-03-01T12:00:00")
iss = Keplerian.from_km_deg(6780.0, 0.0005, 51.6, 40.0, 90.0, 0.0, epoch=epoch)
state = iss.to_state()                          # Cartesian state in GCRF
state.to_keplerian(AnomalyType.TRUE).e          # back to elements
state.to_equinoctial()                          # regular for circular and equatorial orbits
sun_position(epoch, Frame.GCRF)                 # analytic Sun, about 0.1 percent
```

Element sets (`Keplerian`, `Equinoctial`, `Circular`) describe elliptic orbits in an inertial
frame, carry their epoch, frame and GM, and support true, mean and eccentric anomaly.
Circular and equatorial orbits give finite elements with documented conventions.

## Keplerian propagation

```python
from ratakit import Epoch, KeplerPropagator, Keplerian

epoch = Epoch.from_iso("2024-03-01T12:00:00")
orbit = Keplerian.from_km_deg(7000.0, 0.01, 51.6, 40.0, 90.0, 0.0, epoch=epoch)
prop = KeplerPropagator(orbit)                     # also accepts a State or other element sets
prop.propagate(epoch + 3600.0)                     # State, same frame as the orbit
prop.propagate(Epoch.range(epoch, duration_s=86400.0, step_s=60.0))   # StateArray
prop.period_s                                      # inf for parabolic and hyperbolic orbits
```

The solver uses universal variables, so elliptic, parabolic and hyperbolic orbits (and straight
radial motion) share one algorithm. Time is reduced modulo the period for ellipses, so a whole
number of periods returns the initial state and accuracy does not degrade with revolutions.

## Passes and events

```python
from ratakit import (
    EclipseDetector, ElevationMask, GroundStation, NodeDetector, Sgp4Propagator, Tle,
    find_events, find_passes, passes_to_array,
)

iss = Tle.from_lines(line1, line2)
sat = Sgp4Propagator(iss)
toronto = GroundStation("Toronto", lat_deg=43.65, lon_deg=-79.38, alt_m=76.0,
                        mask=ElevationMask.constant(10.0))      # or ElevationMask.table(az, el)
passes = find_passes(sat, toronto, iss.epoch, iss.epoch + 7 * 86400.0)
passes[0].aos, passes[0].tca, passes[0].los, passes[0].max_elevation_deg
passes_to_array(passes)                                          # structured NumPy array

events = find_events(sat, [EclipseDetector("umbra"), NodeDetector()], iss.epoch, iss.epoch + 86400.0)
[(e.epoch, e.label) for e in events]                             # "umbra entry", "ascending node", ...
toronto.look_angles(sat.propagate(iss.epoch + 600.0))            # azimuth, elevation, range, range rate
```

Detectors: `ElevationDetector` (AOS/LOS), `EclipseDetector` (umbra or penumbra of the WGS84
ellipsoid), `NodeDetector`, `ApsideDetector` and `FunctionDetector` for your own function of the
state. The search samples every detector at `max_check_s` (60 s) in one vectorized call and
refines each crossing with Brent's method to `threshold_s` (1 ms). Short passes that rise and set
within one sampling step are still found. Any propagator works; a numerical propagator is
integrated once and evaluated from its dense output.

## Numerical propagation

```python
from ratakit import (
    Drag, Epoch, HarmonicGravity, Keplerian, NumericalPropagator,
    SolarRadiationPressure, ThirdBody,
)

epoch = Epoch.from_iso("2024-03-01T12:00:00")
state = Keplerian.from_km_deg(6900.0, 0.001, 97.5, 40.0, 90.0, 0.0, epoch=epoch).to_state()
forces = [
    HarmonicGravity(20, 20),                              # bundled EGM96 up to 70x70, or a .gfc file
    Drag(area_m2=2.0, cd=2.2, mass_kg=100.0),             # Harris-Priester or exponential
    SolarRadiationPressure(area_m2=2.0, cr=1.5, mass_kg=100.0),   # conical Earth shadow
    ThirdBody("sun"), ThirdBody("moon"),
]
prop = NumericalPropagator(state, forces)                 # DOP853 (default) or RK45
states = prop.propagate(Epoch.range(epoch, duration_s=86400.0, step_s=60.0))
result = prop.run(Epoch.range(epoch, duration_s=30 * 86400.0, step_s=600.0))
result.stopped_early, result.stop_reason                  # e.g. altitude below 100 km
```

Each force can be used on its own. Output epochs come from the integrator's dense output, and
the integration restarts exactly at shadow entry and exit so that results do not depend on the
step size. The Sun and Moon come from analytic series: against Orekit with JPL DE440 this adds
about 10 m over 7 days in LEO, mostly through the position of the drag bulge.

## TLE and SGP4

```python
from ratakit import Epoch, Frame, Sgp4Propagator, Tle, parse_tle_file, propagate_tles

iss = Tle.from_lines(
    "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
    "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537",
)
sat = Sgp4Propagator(iss)
sat.propagate(iss.epoch + 600.0)                     # State in TEME, metres and m/s
sat.propagate(iss.epoch + 600.0, Frame.ITRF)         # or any other frame

epochs = Epoch.range(iss.epoch, duration_s=86400.0, step_s=60.0)
states, errors = propagate_tles([iss] * 1000, epochs, Frame.GCRF)   # (1000, 1441, 6), (1000, 1441)
```

`parse_tle_file` reads two-line and three-line (named) files. Malformed lines raise `TleError`
naming the line and column, and checksums are verified. SGP4 failures such as decay raise
`Sgp4Error` with the SGP4 code; in `propagate_tles` the failed rows are NaN with the code in
`errors`. Elapsed time since the TLE epoch is the exact SI time difference, so leap seconds are
counted. The default AFSPC operation mode reproduces Vallado's verification vectors.

## CCSDS and CSV files

```python
from ratakit import Oem, Opm, read_oem, read_opm, write_csv, write_oem, write_opm

oem = Oem.from_states(states, "MYSAT", "2024-001A", originator="KACT")   # one Earth-centred segment
text = write_oem(oem)                                  # KVN, CCSDS 502.0-B-3
segment = read_oem(text).segments[0]
segment.metadata.ref_frame, segment.to_states()        # StateArray in a Ratakit frame

opm = read_opm(open("orbit.opm").read())               # state, Keplerian, spacecraft, covariance,
opm.to_state(), opm.maneuvers, opm.covariance          # maneuvers, user-defined parameters
write_csv(states, "states.csv")                        # header with frame, time scale and units
```

OEM and OPM versions 2.0 and 3.0 are read and written in KVN, including covariance blocks,
accelerations and day-of-year epochs. Values are stored in SI units. Messages for other centres or
frames (for example Mars) are read as they are, and only `to_states()` needs an Earth-centred frame
Ratakit models. Errors give the line number and the missing or invalid keyword. All segments of an
OEM must share one `TIME_SYSTEM`, as Orekit requires.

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

## Performance

Mean of 3 runs on an Apple M4 Max, Python 3.12, single process (`pytest benchmarks`):

| Benchmark | Target | Time |
|---|---|---|
| SGP4, 1,000 TLEs × 1,440 epochs | 3 s | 0.30 s |
| GCRF to ITRF (IAU 2006/2000A), 100,000 states | 1 s | 0.11 s |
| Numerical, 1-day LEO, EGM96 20×20, 60 s output | 5 s | 0.97 s |
| Numerical, 1-day LEO, full force model (20×20, drag, SRP, Sun, Moon) | | 4.2 s |
| Keplerian, 100,000 epochs | | 0.04 s |
| GCRF to TEME, 100,000 states | | 0.88 s |
| Passes over a station, 7 days (ISS) | | 1.4 s |
| Umbra entries and exits, 7 days (ISS) | | 2.0 s |
| OEM write and read, 10,000 lines | | 0.61 s |

CI runs the benchmarks on every push to `main` and fails if a target is missed.

## Accuracy

Validation tests run in CI and compare against independent references. The main results are
below; [VALIDATION.md](https://github.com/kactlabs/ratakit/blob/main/VALIDATION.md) lists all
of them.

| Module              | Reference                   | Result                      |
| ------------------- | --------------------------- | --------------------------- |
| UTC/TAI offsets     | IERS Bulletin C             | exact at every leap second  |
| TDB-TT              | SOFA/ERFA `dtdb`          | < 1 microsecond (1972-2050) |
| GCRF to ITRF        | ERFA `c2t06a`, same EOP   | about 0.02 mm at LEO        |
| GCRF to ITRF        | Vallado, Example 3-15       | about 6 mm, 1e-8 km/s       |
| TOD, MOD, TEME      | ERFA IAU 1976/1980 matrices | machine precision           |
| SGP4/SDP4           | Vallado SGP4-VER.TLE vectors | under 0.1 mm, 0.5 um/s     |
| Kepler, elements    | Vallado examples 2-1, 2-5   | within the printed digits   |
| Universal Kepler    | Kepler, Barker, hyperbolic eq. | 1e-12 relative; period closure < 1e-6 m |
| Element round trips | property tests, e < 0.99    | below 1e-12 relative        |
| Sun and Moon        | ERFA epv00 and moon98       | Sun 34 arcsec; Moon 4.5 arcmin, 500 km |
| Numerical, 7-day LEO | Orekit 13, same models and ephemerides | 0.78 m (gravity alone 2 cm) |
| Numerical, 7-day LEO | Orekit 13 with DE440; Ratakit analytic Sun/Moon | 9.4 m |
| Passes, 7-day ISS   | Orekit 13 ElevationDetector and extremum | AOS/LOS 0.5 ms, max elevation 6e-5 deg |
| Eclipses, nodes, apsides | Orekit 13, same TLE         | 27 ms (eclipse, analytic Sun); under 1 ms |
| CCSDS OEM/OPM       | CCSDS 502.0-B-3 examples; Orekit 13 parsers and writers | identical values both ways |
| Geodetic round trip | closed-form Vermeille       | < 0.1 mm                    |

The remaining modules will get their own validation entries as they are added.

## Licence

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

## Development

    pip install -r requirements.txt
    ruff check . && ruff format --check . && mypy && pytest
    pytest -m "not slow"        # skip the 7-day numerical validation runs (about 30 s each)
    pytest benchmarks           # performance benchmarks with the design targets
