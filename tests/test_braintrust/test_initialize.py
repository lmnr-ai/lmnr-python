"""What `Laminar.initialize(bridges=["braintrust"])` changes in Laminar's own setup.

`init_tracing` is mocked, as in `tests/test_langsmith/test_initialize.py`.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from braintrust.logger import _HTTPBackgroundLogger

from lmnr.opentelemetry_lib.bridges import uninstall_bridges
from lmnr.opentelemetry_lib.bridges.braintrust import BraintrustBridge
from lmnr.opentelemetry_lib.tracing import context as laminar_context
from lmnr.opentelemetry_lib.tracing.instruments import Instruments
from lmnr.sdk.laminar import Laminar

_LAMINAR_STATE = (
    "_Laminar__initialized",
    "_Laminar__project_api_key",
    "_Laminar__base_http_url",
    "_Laminar__global_metadata",
    "_Laminar__base_url_for_debug",
    "_Laminar__http_port_for_debug",
)


@pytest.fixture
def init_tracing(monkeypatch: pytest.MonkeyPatch) -> Generator[MagicMock, None, None]:
    for name in _LAMINAR_STATE:
        monkeypatch.setattr(Laminar, name, getattr(Laminar, name, None))
    monkeypatch.setattr(Laminar, "_Laminar__initialized", False)
    with patch("lmnr.sdk.laminar.init_tracing") as mock:
        yield mock
    uninstall_bridges()


def _kwargs(init_tracing: MagicMock) -> Mapping[str, Any]:
    init_tracing.assert_called_once()
    return init_tracing.call_args.kwargs


def test_bridge_blocks_conflicts_and_keeps_laminar_off_the_global_provider(
    init_tracing: MagicMock,
) -> None:
    original = _HTTPBackgroundLogger._unwrap_lazy_values

    Laminar.initialize(project_api_key="test", bridges=["braintrust"])

    kwargs = _kwargs(init_tracing)
    blocked: set[Instruments] = kwargs["block_instruments"]
    assert BraintrustBridge.conflicting_instruments <= blocked
    assert {Instruments.OPENAI, Instruments.ANTHROPIC, Instruments.LANGCHAIN} <= blocked
    assert Instruments.LANGGRAPH not in blocked
    # Braintrust's OTel integration must not adopt Laminar's provider.
    assert kwargs["set_global_tracer_provider"] is False
    assert laminar_context._inherit_global_context is False
    assert _HTTPBackgroundLogger._unwrap_lazy_values is not original

    uninstall_bridges()
    assert _HTTPBackgroundLogger._unwrap_lazy_values is original


def test_old_braintrust_changes_nothing_in_laminar(
    init_tracing: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "lmnr.opentelemetry_lib.bridges.braintrust._braintrust_version", lambda: "0.2.9"
    )
    original = _HTTPBackgroundLogger._unwrap_lazy_values

    Laminar.initialize(project_api_key="test", bridges=["braintrust"])

    kwargs = _kwargs(init_tracing)
    assert kwargs["block_instruments"] is None
    assert kwargs["set_global_tracer_provider"] is True
    assert _HTTPBackgroundLogger._unwrap_lazy_values is original
