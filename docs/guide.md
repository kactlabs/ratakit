# User guide

This page explains the conventions that run through the whole library. The API reference has
the details of each class and function.

## Units

Ratakit works in SI units: metres, seconds, radians and kilograms. A state vector is
`[x, y, z, vx, vy, vz]` in metres and metres per second. Names carry their unit when it could be
ambiguous (`altitude_m`, `elevation_rad`, `duration_s`), and convenience constructors that
accept kilometres or degrees say so in the argument name, for example
`Keplerian.from_km_deg(a_km, e, inc_deg, ...)`.

## Epochs and time scales

An `Epoch` is an instant stored on the TAI scale as whole days since J2000 plus seconds of the
day, which keeps sub-nanosecond resolution over centuries. Epochs are never raw floats in the
API.

```python
from ratakit import Epoch, TimeScale

t = Epoch.from_iso("2016-12-31T23:59:60.5")          # UTC by default; leap seconds work
t.to_iso(TimeScale.TDB)                               # UTC, TAI, TT, TDB, GPS
t + 3600.0                                            # add seconds
(Epoch.from_iso("2017-01-01") - t).total_seconds()    # 0.5
Epoch.range(t, duration_s=86400.0, step_s=60.0)      # EpochArray for vectorized calls
```

UTC needs the leap-second table, which covers 1972 to its published expiry. UTC after the
expiry raises `TimeError` unless you pass `allow_extrapolation=True`.

## Earth orientation data

Frames that involve the rotating Earth need Earth orientation parameters (EOP). Ratakit ships a
snapshot of the IERS `finals2000A` file and the leap-second file, so it works offline.
`ratakit.data.update()` downloads current files into your user cache, and later sessions use
them automatically. EOP requested after the last tabulated day returns the last values with a
`RatakitWarning`. A `DataContext` can also be passed explicitly to functions that need it.

## Frames

| Frame | Meaning |
|---|---|
| `GCRF` | Geocentric celestial reference frame (the inertial base frame) |
| `EME2000` | Mean equator and equinox of J2000 |
| `ITRF` | Earth-fixed, IAU 2006/2000A CIO-based transformation with EOP |
| `TEME` | The output frame of SGP4 |
| `TOD`, `MOD` | True and mean of date (IAU 1976/1980) |

`transform_states(pv, epochs, from_frame, to_frame)` converts `(6,)` or `(N, 6)` states; the
velocity includes the rotation-rate terms. Local orbital frames (`RTN`, `TNW`, `LVLH`) are
available through `ratakit.frames.to_local` and `from_local`.

## States and element sets

`State` and `StateArray` carry their epoch(s), frame and central-body GM. `Keplerian`,
`Equinoctial` and `Circular` describe elliptic orbits in an inertial frame and convert to and
from states. Circular and equatorial orbits give finite elements; the conventions are in the
`ratakit.orbits` documentation.

## Propagators

All propagators share one method: `propagate(epoch_or_epochs, frame=None)` returns a `State` for
an `Epoch` and a `StateArray` for an `EpochArray`.

| Propagator | Use |
|---|---|
| `Sgp4Propagator(tle)` | TLEs; `propagate_tles` for many TLEs at once, `(K, M, 6)` |
| `KeplerPropagator(orbit)` | Two-body motion for any conic section |
| `NumericalPropagator(state, forces)` | High fidelity: gravity field, drag, SRP, Sun and Moon |

`NumericalPropagator.run()` also reports an early stop, for example when the altitude falls
below 100 km, and `ephemeris(start, end)` integrates once for many later queries.

## Events

`find_events(propagator, detectors, start, end)` samples each detector's function every
`max_check_s` (60 s) and refines each zero crossing with Brent's method to 1 ms. `find_passes`
builds on the elevation detector and returns `Pass` objects with AOS, TCA, LOS and maximum
elevation.

## Files

`read_oem`, `write_oem`, `read_opm` and `write_opm` handle CCSDS Orbit Data Messages in KVN
format, versions 2.0 and 3.0. `write_csv` exports a `StateArray` with its frame and time scale in
the header. TLEs are read with `Tle.from_lines` and `parse_tle_file`.

## Errors

Every error is a subclass of `RatakitError`: `TimeError`, `DataError`, `FrameError`,
`OrbitError`, `TleError`, `Sgp4Error` (with the SGP4 `code`), `PropagationError`, `EventError` and
`CcsdsError`. File errors name the line, and the column or keyword.
