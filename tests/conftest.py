from collections.abc import Iterator
from pathlib import Path

import pytest

from ratakit import data


@pytest.fixture(autouse=True)
def isolated_data_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Never read or write the real user cache, and reset the active context per test."""
    monkeypatch.setattr(data, "cache_dir", lambda: tmp_path / "cache")
    data.set_data_context(None)
    yield
    data.set_data_context(None)
