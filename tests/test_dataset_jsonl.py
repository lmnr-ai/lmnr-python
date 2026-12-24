from pathlib import Path

import pytest

from lmnr.sdk.datasets.file_utils import load_from_paths


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_jsonl_loads_unicode_line_separators_inside_strings(tmp_path: Path, separator: str) -> None:
    """JSON allows these characters unescaped, so only a newline ends a record."""
    path = tmp_path / "dataset.jsonl"
    _ = path.write_bytes(f'{{"data": "a{separator}b"}}\r\n\n{{"data": "c"}}\n'.encode())

    assert load_from_paths([path]) == [{"data": f"a{separator}b"}, {"data": "c"}]
