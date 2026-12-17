import pytest

import ratakit
from ratakit import errors


@pytest.mark.parametrize(
    "name",
    [
        "TimeError",
        "DataError",
        "FrameError",
        "TleError",
        "Sgp4Error",
        "OrbitError",
        "PropagationError",
        "EventError",
        "CcsdsError",
    ],
)
def test_subclasses_ratakit_error(name: str) -> None:
    cls = getattr(ratakit, name)
    assert issubclass(cls, ratakit.RatakitError)
    assert getattr(errors, name) is cls


def test_sgp4_error_carries_code() -> None:
    err = ratakit.Sgp4Error("decayed", code=6)
    assert err.code == 6
    assert str(err) == "decayed"


def test_warning_category() -> None:
    assert issubclass(ratakit.RatakitWarning, UserWarning)
