from pathlib import Path

import pytest

from lmnr.sdk.datasets.file_utils import load_from_paths


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_jsonl_loads_unicode_line_separators_inside_strings(tmp_path: Path, separator: str) -> None:
    """JSON allows these characters unescaped, so only a newline ends a record."""
    path = tmp_path / "dataset.jsonl"
    _ = path.write_bytes(f'{{"data": "a{separator}b"}}\r\n\n{{"data": "c"}}\n'.encode())

    assert load_from_paths([path]) == [{"data": f"a{separator}b"}, {"data": "c"}]


def test_jsonl_written_in_the_default_encoding_loads(tmp_path: Path) -> None:
    """The CLI writes JSONL with the platform's default encoding, so read it the same way."""
    path = tmp_path / "dataset.jsonl"
    with path.open("w") as f:
        _ = f.write('{"data": "caf\u00e9"}\n')

    assert load_from_paths([path]) == [{"data": "caf\u00e9"}]
