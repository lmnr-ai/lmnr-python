import csv
from pathlib import Path

import pytest

from lmnr.sdk.datasets.file_utils import load_from_paths


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\n\n"])
def test_csv_keeps_line_breaks_inside_quoted_values(tmp_path: Path, line_break: str) -> None:
    """Quoted CSV values can span lines, and the line breaks are part of the value."""
    rows = [{"data": f"Header{line_break}00042", "target": "00042"}, {"data": "b", "target": "c"}]
    path = tmp_path / "dataset.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["data", "target"])
        writer.writeheader()
        writer.writerows(rows)

    assert load_from_paths([path]) == rows


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_csv_rows_end_at_unquoted_line_breaks(tmp_path: Path, newline: str) -> None:
    path = tmp_path / "dataset.csv"
    _ = path.write_bytes(newline.join(["data,target", "a,b", "", "c,d"]).encode())

    assert load_from_paths([path]) == [{"data": "a", "target": "b"}, {"data": "c", "target": "d"}]
