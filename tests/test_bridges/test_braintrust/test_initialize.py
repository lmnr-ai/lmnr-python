"""What `Laminar.initialize(bridges=["braintrust"])` changes in Laminar's own setup.

`init_tracing` is mocked (`tests/test_bridges/conftest.py`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest
from braintrust.logger import _HTTPBackgroundLogger

from lmnr.opentelemetry_lib.bridges import uninstall_bridges
from lmnr.opentelemetry_lib.bridges.braintrust import BraintrustBridge
from lmnr.opentelemetry_lib.tracing import context as laminar_context
from lmnr.opentelemetry_lib.tracing.instruments import Instruments
from lmnr.sdk.laminar import Laminar


def test_bridge_blocks_conflicts_and_keeps_laminar_off_the_global_provider(
    init_kwargs: Callable[[], Mapping[str, Any]],
) -> None:
    original = _HTTPBackgroundLogger._unwrap_lazy_values

    Laminar.initialize(project_api_key="test", bridges=["braintrust"])

    kwargs = init_kwargs()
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
    init_kwargs: Callable[[], Mapping[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "lmnr.opentelemetry_lib.bridges.braintrust._braintrust_version", lambda: "0.2.9"
    )
    original = _HTTPBackgroundLogger._unwrap_lazy_values

    Laminar.initialize(project_api_key="test", bridges=["braintrust"])

    kwargs = init_kwargs()
    assert kwargs["block_instruments"] is None
    assert kwargs["set_global_tracer_provider"] is True
    assert _HTTPBackgroundLogger._unwrap_lazy_values is original
