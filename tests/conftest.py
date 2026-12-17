from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from ratakit import data
from ratakit._impl.eop import EopTable


@pytest.fixture(autouse=True)
def isolated_data_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Never read or write the real user cache, and reset the active context per test."""
    monkeypatch.setattr(data, "cache_dir", lambda: tmp_path / "cache")
    data.set_data_context(None)
    yield
    data.set_data_context(None)


@pytest.fixture
def make_context() -> Callable[..., data.DataContext]:
    """Factory for a DataContext with constant EOP over MJD 41684-62000 (bundled leap seconds)."""
    bundled = data.DataContext.bundled()

    def factory(
        xp: float = 0.0,
        yp: float = 0.0,
        dut1: float = 0.0,
        dx: float = 0.0,
        dy: float = 0.0,
        lod: float = 0.0,
    ) -> data.DataContext:
        mjd = np.arange(41684.0, 62000.0)
        z = np.zeros_like(mjd)
        table = EopTable(mjd, z + xp, z + yp, z + dut1, z + lod, z + dx, z + dy, z.astype(bool))
        return data.DataContext(bundled.leap_seconds, table)

    return factory
