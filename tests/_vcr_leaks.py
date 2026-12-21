"""Detect VCR patches that outlive their cassette.

A cassette patches the HTTP clients' transport methods for the length of one
test. A patch that survives its test makes every later local HTTP call
(`MockTransport`s, fake servers) replay against that test's cassette and fail
with `CannotOverwriteExistingCassetteException`, dozens of tests downstream of
the test that leaked it. `tests/conftest.py` calls `check_and_restore()` after
every test's teardown: a leak fails that test with the details below and the
originals are put back, so the rest of the run is unaffected.

The originals are the ones vcrpy itself saved when `vcr.patch` was imported,
so "leaked" means exactly "not what VCR restores on exit". Covered: httpx,
httpx2, aiohttp and `http.client`, the clients this suite's tests and SDKs use.

The leaks seen so far all came from vcrpy 9's cross-thread `force_reset()` race
(tests/AGENTS.md), which vcrpy 10 fixes. The workarounds for it are marked
`TODO(vcrpy 10)` and go with that bump; this check stays as a cheap guard.
"""

from __future__ import annotations

import importlib
import inspect
import threading
from types import ModuleType
from typing import Any

vcr_patch: ModuleType | None
try:
    import vcr.patch as vcr_patch
except ImportError:
    # The Harbor adapter job runs `tests/` without dev dependencies: no vcrpy,
    # so no cassettes to leak, and the check does nothing.
    vcr_patch = None

# (module, attribute path on it, name of vcrpy's saved original in vcr.patch)
_TRANSPORTS: list[tuple[str, str, str]] = [
    ("HTTPTransport", "handle_request", "HttpTransport_handle_request"),
    ("AsyncHTTPTransport", "handle_async_request", "AsyncHttpTransport_handle_async_request"),
    ("WSGITransport", "handle_request", "WsgiTransport_handle_request"),
    ("ASGITransport", "handle_async_request", "AsgiTransport_handle_async_request"),
    ("MockTransport", "handle_request", "MockTransport_handle_request"),
    ("MockTransport", "handle_async_request", "MockTransport_handle_async_request"),
]
_TARGETS: list[tuple[str, str, str]] = [
    *(
        (module, f"{cls}.{method}", f"_{prefix}{saved}")
        for module, prefix in (("httpx", "Httpx"), ("httpx2", "Httpx2"))
        for cls, method, saved in _TRANSPORTS
    ),
    ("aiohttp.client", "ClientSession._request", "_AiohttpClientSessionRequest"),
    ("http.client", "HTTPConnection", "_HTTPConnection"),
    ("http.client", "HTTPSConnection", "_HTTPSConnection"),
]


def _resolve() -> list[tuple[str, Any, str, Any]]:
    """(label, owner, attribute, original) for every target installed here."""
    resolved: list[tuple[str, Any, str, Any]] = []
    if vcr_patch is None:
        return resolved
    for module_name, path, original_name in _TARGETS:
        original = getattr(vcr_patch, original_name, None)
        if original is None:
            continue  # client not installed: vcrpy saved nothing
        try:
            owner: Any = importlib.import_module(module_name)
        except ImportError:
            continue
        *owner_path, attribute = path.split(".")
        for part in owner_path:
            owner = getattr(owner, part)
        resolved.append((f"{module_name}.{path}", owner, attribute, original))
    return resolved


_RESOLVED = _resolve()


def _cassette_path(patched: Any) -> str:
    """The cassette a VCR stub was built for: a class attribute on the
    `http.client` connection classes, a closure variable on the rest."""
    cassette = getattr(patched, "cassette", None)
    if cassette is None and inspect.isfunction(patched):
        cassette = inspect.getclosurevars(patched).nonlocals.get("cassette")
    return str(getattr(cassette, "_path", None) or f"unknown ({patched!r})")


def check_and_restore(nodeid: str) -> str | None:
    """None if every target is VCR's original. Otherwise puts the originals
    back and returns a report naming the cassettes the leaked patches belong to."""
    leaked = [
        (label, owner, attribute, original, getattr(owner, attribute))
        for label, owner, attribute, original in _RESOLVED
        if getattr(owner, attribute) is not original
    ]
    if not leaked:
        return None
    by_cassette: dict[str, list[str]] = {}
    for label, owner, attribute, original, patched in leaked:
        by_cassette.setdefault(_cassette_path(patched), []).append(label)
        setattr(owner, attribute, original)
    lines = [f"VCR patches survived the teardown of {nodeid}:"]
    for path, labels in by_cassette.items():
        lines += [f"  cassette {path}", f"    patched: {', '.join(labels)}"]
    threads = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    lines += [
        "If a cassette above isn't this test's own, the patch was put back late (after",
        "that test closed it), e.g. by an unfinished cassette context being finalized.",
        f"Threads alive: {threads or 'none'}",
        "The originals were restored, so later tests are unaffected.",
    ]
    return "\n".join(lines)
