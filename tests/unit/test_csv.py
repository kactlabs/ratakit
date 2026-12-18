import csv
import io
from pathlib import Path

import numpy as np

from ratakit import AnomalyType, Epoch, Frame, Keplerian, KeplerPropagator, TimeScale, write_csv

EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
STATES = KeplerPropagator(
    Keplerian(6.9e6, 0.001, 1.7, 0.7, 1.6, 0.3, AnomalyType.MEAN, EPOCH, Frame.GCRF)
).propagate(Epoch.range(EPOCH, duration_s=180.0, step_s=60.0))


def test_header_lists_frame_time_scale_and_units() -> None:
    lines = write_csv(STATES).splitlines()
    assert lines[:4] == [
        "# frame: GCRF",
        "# time_scale: UTC",
        "# units: m, m/s",
        "epoch,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps",
    ]
    assert lines[4].startswith("2024-03-01T12:00:00.000000000,")
    assert len(lines) == 4 + len(STATES)


def test_values_read_back_exactly() -> None:
    text = write_csv(STATES)
    rows = list(csv.reader(io.StringIO("\n".join(text.splitlines()[3:]))))
    values = np.array([[float(v) for v in row[1:]] for row in rows[1:]])
    np.testing.assert_array_equal(values, STATES.pv)
    assert [Epoch.from_iso(row[0]) for row in rows[1:]] == list(STATES.epochs)


def test_time_scale_and_file_output(tmp_path: Path) -> None:
    path = tmp_path / "states.csv"
    text = write_csv(STATES.to_frame(Frame.ITRF), path, time_scale=TimeScale.TAI, epoch_digits=3)
    assert path.read_text() == text
    assert "# frame: ITRF" in text and "# time_scale: TAI" in text
    assert text.splitlines()[4].startswith("2024-03-01T12:00:37.000,")
