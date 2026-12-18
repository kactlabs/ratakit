# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Orbit states and element sets: `State`, `StateArray`, `Keplerian`, `Equinoctial` and `Circular`
  with true, mean and eccentric anomalies and documented conventions for circular and equatorial
  orbits.
- Central bodies (`EARTH`, `SUN`, `MOON`) and analytic Sun and Moon positions.
- TLE parsing and formatting (`Tle`, `parse_tle_file`) for two- and three-line files, with
  checksum and field validation and errors that name the line and column.
- SGP4/SDP4 propagation (`Sgp4Propagator`, `propagate_tles`) with batch output of shape
  `(K, M, 6)`, typed SGP4 error codes and leap-second-exact elapsed time.
- Two-body propagation with universal variables (`KeplerPropagator`) for elliptic, parabolic and
  hyperbolic orbits.
- Numerical propagation (`NumericalPropagator`) with DOP853 and RK45, dense output, a stop
  altitude, a reusable dense ephemeris and the force models `PointMassGravity`, `HarmonicGravity`
  (bundled EGM96 up to 70x70 or ICGEM files), `Drag` (Harris-Priester or exponential),
  `SolarRadiationPressure` (conical shadow of the WGS84 ellipsoid) and `ThirdBody`.
- Event detection (`find_events`, `find_passes`) with `GroundStation`, `ElevationMask` and the
  elevation, eclipse, node, apside and function detectors; passes as `Pass` objects or a
  structured NumPy array.
- CCSDS Orbit Data Messages in KVN (`read_oem`, `write_oem`, `read_opm`, `write_opm`), versions
  2.0 and 3.0, including covariances, maneuvers and user-defined parameters; CSV export
  (`write_csv`).
- `OrbitError` for invalid orbits, states and bodies.
- Validation against Orekit 13, ERFA and published examples, recorded in `VALIDATION.md`;
  performance benchmarks; API documentation (MkDocs) and example notebooks.

### Changed

- The analytic Sun position now follows Meeus, chapter 25 (34 arcseconds instead of about
  5 arcminutes).
- `Sgp4Propagator.propagate` takes `frame=None` for its natural TEME output, like every other
  propagator.

### Fixed

- Kepler's equation now converges near periapsis of nearly parabolic orbits (e close to 1).

## [0.0.3] - 2026-12-17

### Added

- Reference frames GCRF, EME2000, ITRF (IAU 2006/2000A, CIO based, with EOP), TEME, TOD and MOD,
  and the local orbital frames RTN, TNW and LVLH (`transform_states`, `rotation`).
- WGS84 geodetic conversions (`Geodetic`).

## [0.0.2] - 2026-12-17

### Added

- Time scales UTC, TAI, TT, TDB and GPS with leap seconds (`Epoch`, `EpochArray`, `Duration`).
- Bundled IERS EOP and leap-second data, `DataContext` and `ratakit.data.update()`.
- Exception hierarchy under `RatakitError`.

## [0.0.1] - 2026-12-17

### Added

- Placeholder release reserving the package name.

[Unreleased]: https://github.com/kactlabs/ratakit/compare/v0.0.3...HEAD
[0.0.3]: https://github.com/kactlabs/ratakit/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/kactlabs/ratakit/releases/tag/v0.0.2
[0.0.1]: https://pypi.org/project/ratakit/0.0.1/
