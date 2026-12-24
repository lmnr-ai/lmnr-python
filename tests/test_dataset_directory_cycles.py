from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from lmnr.sdk.datasets.file_utils import _collect_files, load_from_paths


def directory_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except NotImplementedError:
        pytest.skip("Directory symlinks are not supported")
    except OSError as exc:
        if exc.errno in {errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.ENOSYS} or getattr(
            exc, "winerror", None
        ) in {50, 1314}:
            pytest.skip(f"Directory symlinks unavailable: {exc}")
        raise


def test_recursive_directory_cycle_does_not_repeat_files_or_records(tmp_path: Path) -> None:
    child = tmp_path / "child"
    child.mkdir()
    data = child / "sample.jsonl"
    _ = data.write_text('{"value": 1}\n', encoding="utf-8")
    directory_symlink(child / "back", tmp_path)

    assert load_from_paths([tmp_path], recursive=True) == [{"value": 1}]
    assert _collect_files([tmp_path], recursive=True) == [data]


def test_nested_files_and_explicit_paths(tmp_path: Path) -> None:
    child = tmp_path / "child"
    child.mkdir()
    root_file = tmp_path / "root.json"
    _ = root_file.write_text('{"value": 1}', encoding="utf-8")
    nested_file = child / "nested.jsonl"
    _ = nested_file.write_text('{"value": 2}\n', encoding="utf-8")
    _ = (child / "ignored.txt").write_text("ignored", encoding="utf-8")

    assert _collect_files([tmp_path]) == [root_file]
    assert set(_collect_files([tmp_path], recursive=True)) == {root_file, nested_file}
    assert sorted(item["value"] for item in load_from_paths([tmp_path], recursive=True)) == [1, 2]
    assert load_from_paths([nested_file, nested_file]) == [{"value": 2}, {"value": 2}]


def test_noncyclic_directory_aliases_are_collected_independently(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    data = source / "sample.jsonl"
    _ = data.write_text('{"value": 1}\n', encoding="utf-8")
    alias = tmp_path / "alias"
    directory_symlink(alias, source)

    assert set(_collect_files([tmp_path], recursive=True)) == {data, alias / data.name}
    assert load_from_paths([tmp_path], recursive=True) == [{"value": 1}, {"value": 1}]
    assert _collect_files([source, alias], recursive=True) == [data, alias / data.name]


def test_cycle_reached_through_multiple_aliases(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    nested = outside / "nested"
    nested.mkdir()
    _ = (root / "root.json").write_text('{"value": 1}', encoding="utf-8")
    _ = (nested / "nested.json").write_text('{"value": 2}', encoding="utf-8")
    directory_symlink(root / "first", outside)
    directory_symlink(outside / "second", nested)
    directory_symlink(nested / "back", root)

    files = _collect_files([root], recursive=True)
    assert set(files) == {
        root / "root.json",
        root / "first" / "nested" / "nested.json",
        root / "first" / "second" / "nested.json",
    }
    assert sorted(item["value"] for item in load_from_paths([root], recursive=True)) == [1, 2, 2]


def test_self_referential_symlink_is_ignored(tmp_path: Path) -> None:
    data = tmp_path / "sample.json"
    _ = data.write_text('{"value": 1}', encoding="utf-8")
    directory_symlink(tmp_path / "loop", Path("loop"))

    assert _collect_files([tmp_path], recursive=True) == [data]


def test_recursive_file_order_matches_directory_iteration(tmp_path: Path) -> None:
    for name in ("z.json", "a.json", "m.json"):
        _ = (tmp_path / name).write_text("{}", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    _ = (nested / "one.json").write_text("{}", encoding="utf-8")
    _ = (nested / "two.json").write_text("{}", encoding="utf-8")

    expected: list[Path] = []
    for item in tmp_path.iterdir():
        expected.extend(item.iterdir() if item.is_dir() else [item])
    assert _collect_files([tmp_path], recursive=True) == expected
    assert _collect_files(list(reversed(expected)), recursive=True) == list(reversed(expected))


def test_cycle_with_different_resolved_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = tmp_path / "child"
    child.mkdir()
    data = tmp_path / "sample.json"
    _ = data.write_text('{"value": 1}', encoding="utf-8")
    directory_symlink(child / "back", tmp_path)
    original_resolve = Path.resolve

    def resolve_with_different_spelling(path: Path, *args: object, **kwargs: object) -> Path:
        resolved = original_resolve(path)
        if path.name == "back":
            return resolved / "simulated-alternate-spelling"
        return resolved

    monkeypatch.setattr(Path, "resolve", resolve_with_different_spelling)
    assert load_from_paths([tmp_path], recursive=True) == [{"value": 1}]


def test_unavailable_directory_identity_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = tmp_path / "child"
    child.mkdir()
    original_stat = Path.stat

    def stat_without_inode(path: Path, *args: object, **kwargs: object) -> os.stat_result:
        result = original_stat(path)
        if path == child:
            values = list(result)
            values[1] = 0
            return os.stat_result(values)
        return result

    monkeypatch.setattr(Path, "stat", stat_without_inode)
    with pytest.raises(OSError, match="directory identity"):
        _ = _collect_files([tmp_path], recursive=True)
