# Ratakit

**Orekit-grade flight dynamics, native to Python. No JVM.**

*Rata* means "orbit" in Finnish. Ratakit is an open-source, pure-Python flight-dynamics library
for satellites: time scales, Earth orientation, reference frames, orbit representations, TLE and
SGP4, Keplerian and numerical propagation, event detection and CCSDS orbit messages, with NumPy
batch APIs. It gives Python teams the capabilities of [Orekit](https://www.orekit.org/) without a
JVM inside Python.

## Install

```
pip install ratakit
```

Python 3.10 or newer. The dependencies are NumPy, SciPy, `sgp4` and `platformdirs`.

## A first look

```python
import ratakit as rk

iss = rk.Tle.from_lines(
    "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
    "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537",
)
sat = rk.Sgp4Propagator(iss)
toronto = rk.GroundStation("Toronto", 43.65, -79.38, 76.0, rk.ElevationMask.constant(10.0))

state = sat.propagate(iss.epoch + 600.0, rk.Frame.GCRF)          # metres and m/s
passes = rk.find_passes(sat, toronto, iss.epoch, iss.epoch + 86400.0)
print(passes[0].aos.to_iso(), round(passes[0].max_elevation_deg, 1))
```

## Where to go next

- The [user guide](guide.md) explains the conventions: epochs and time scales, frames, units,
  states, propagators, events and files.
- The [notebooks](notebooks.md) are worked examples, including a migration guide from
  orekit_jpype.
- [Validation](validation.md) lists every comparison with Orekit, ERFA and published examples,
  with tolerances and measured errors.
- The API reference documents every public class and function.

Ratakit is dual-licensed under MIT or Apache-2.0.
