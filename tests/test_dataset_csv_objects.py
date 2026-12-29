import json
import uuid
from pathlib import Path

import pytest

from lmnr.cli.datasets import _print_data_to_console, _write_data_to_file
from lmnr.sdk.datasets.file_utils import load_from_paths
from lmnr.sdk.types import Datapoint

DATAPOINTS = [
    Datapoint(
        data={"question": "2+2?", "strict": True, "hint": None},
        target=["4", "four"],
        metadata={},
        id=uuid.UUID("01890000-0000-7000-8000-000000000000"),
    ),
    Datapoint(
        data="plain text",
        target="[not json",
        metadata={"lang": "en"},
        id=uuid.UUID("01890000-0000-7000-8000-000000000001"),
        task_id="task-1",
    ),
]


def test_csv_file_round_trip_keeps_objects(tmp_path: Path) -> None:
    path = tmp_path / "export.csv"
    assert _write_data_to_file(DATAPOINTS, path)

    loaded = [
        Datapoint.model_validate({k: v for k, v in row.items() if k != "created_at"})
        for row in load_from_paths([path])
    ]

    assert loaded == DATAPOINTS


def test_csv_console_output_writes_objects_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert _print_data_to_console(DATAPOINTS[:1], "csv")

    out = capsys.readouterr().out
    assert json.dumps(DATAPOINTS[0].data, separators=(",", ":")).replace('"', '""') in out
    assert '"[""4"",""four""]"' in out


def test_csv_load_keeps_other_cells_as_text(tmp_path: Path) -> None:
    path = tmp_path / "dataset.csv"
    _ = path.write_text("data,target\n42,{broken\ntrue,\n")

    assert load_from_paths([path]) == [
        {"data": "42", "target": "{broken"},
        {"data": "true", "target": ""},
    ]
