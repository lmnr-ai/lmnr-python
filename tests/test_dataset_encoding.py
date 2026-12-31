from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
import pytest

from lmnr.cli.datasets import _write_data_to_file
from lmnr.sdk.datasets.file_utils import load_from_paths
from lmnr.sdk.types import Datapoint

TEXT = "Café 東京"


@pytest.fixture
def cp1252_locale(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make files opened without an encoding behave as on a cp1252 Windows locale."""
    real_open: Callable[..., Any] = Path.open

    def open_with_cp1252_default(
        self: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> Any:
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "cp1252"
        return real_open(self, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", open_with_cp1252_default)


@pytest.mark.usefixtures("cp1252_locale")
@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_jsonl_is_read_as_utf8(tmp_path: Path, bom: bytes) -> None:
    path = tmp_path / "dataset.jsonl"
    records = [{"data": TEXT}, {"data": "second"}]
    _ = path.write_bytes(bom + b"".join(orjson.dumps(record) + b"\n" for record in records))

    assert load_from_paths([path]) == records


@pytest.mark.usefixtures("cp1252_locale")
@pytest.mark.parametrize("output_format", ["json", "jsonl"])
def test_pulled_dataset_is_written_as_utf8(tmp_path: Path, output_format: str) -> None:
    path = tmp_path / f"dataset.{output_format}"

    assert _write_data_to_file([Datapoint(data=TEXT)], path)

    assert TEXT in path.read_bytes().decode("utf-8")
    assert load_from_paths([path])[0]["data"] == TEXT
