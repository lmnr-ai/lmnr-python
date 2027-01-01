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


def test_csv_round_trip_preserves_large_integers(tmp_path: Path) -> None:
    path = tmp_path / "export.csv"
    number = 2**80 + 1
    point = Datapoint(data={"id": number}, target=[-number], id=uuid.uuid4())
    assert _write_data_to_file([point], path)

    (row,) = load_from_paths([path])
    assert row["data"] == {"id": number}
    assert row["target"] == [-number]


def test_csv_preserves_line_separators_and_multiline_text(tmp_path: Path) -> None:
    path = tmp_path / "export.csv"
    point = Datapoint(data={"text": "a\u0085b\u2028c\u2029d"}, target="a\nb", id=uuid.uuid4())
    assert _write_data_to_file([point], path)

    (row,) = load_from_paths([path])
    assert row["data"] == point.data
    assert row["target"] == point.target


@pytest.mark.parametrize("column", ["task_id", "taskId"])
def test_csv_omits_empty_task_id(tmp_path: Path, column: str) -> None:
    path = tmp_path / "dataset.csv"
    _ = path.write_text(f"data,{column}\nx,\ny,t1\n")

    assert load_from_paths([path]) == [{"data": "x"}, {"data": "y", column: "t1"}]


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
