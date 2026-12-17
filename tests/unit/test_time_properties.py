"""Property tests for time-scale round trips and Epoch arithmetic."""

from fractions import Fraction

from hypothesis import given
from hypothesis import strategies as st

from ratakit import Duration, Epoch, TimeScale

NS_PER_DAY = 86400 * 10**9

# Instants between 1972-01-01 and 2027-06-27 expressed as TAI days since J2000.
tai_days = st.integers(min_value=-10226, max_value=10000)
nanos = st.integers(min_value=0, max_value=NS_PER_DAY - 1)


def _epoch(days: int, ns: int) -> Epoch:
    return Epoch(days, ns / 1e9)


@given(tai_days, nanos, st.sampled_from(list(TimeScale)))
def test_scale_round_trip_is_sub_nanosecond(days: int, ns: int, scale: TimeScale) -> None:
    e = _epoch(days, ns)
    back = Epoch.from_iso(e.to_iso(scale, digits=9), scale)
    assert abs((back - e).total_seconds()) < 1e-9


@given(st.integers(-36525, 36525), nanos, st.integers(-36525, 36525), nanos)
def test_subtraction_is_exact_to_1ns_over_100_years(d1: int, n1: int, d2: int, n2: int) -> None:
    a, b = _epoch(d1, n1), _epoch(d2, n2)
    dur = a - b
    exact_ns = (d1 - d2) * NS_PER_DAY + (n1 - n2)
    got_ns = Fraction(dur.days) * NS_PER_DAY + Fraction(dur.seconds) * 10**9
    assert abs(got_ns - exact_ns) < 1


@given(st.integers(-36525, 36525), nanos, st.integers(-36525, 36525), nanos)
def test_add_then_subtract_recovers_epoch(d1: int, n1: int, d2: int, n2: int) -> None:
    a = _epoch(d1, n1)
    delta = Duration(d2, n2 / 1e9)
    assert abs(((a + delta) - a - delta).total_seconds()) < 1e-9
