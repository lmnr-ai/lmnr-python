"""What `Laminar.initialize(bridges=["openinference"])` changes in Laminar's
own setup. `init_tracing` is mocked, as in `tests/test_bridges/test_langfuse`."""

from __future__ import annotations

from collections.abc import Generator
from unittest.mock import MagicMock, patch

import pytest

from lmnr.opentelemetry_lib.bridges import (
    get_bridge,
    resolve_bridges,
    uninstall_bridges,
)
from lmnr.opentelemetry_lib.bridges.base import Bridge
from lmnr.opentelemetry_lib.bridges.openinference import OpenInferenceBridge
from lmnr.opentelemetry_lib.tracing import context as laminar_context
from lmnr.opentelemetry_lib.tracing.context import set_inherit_global_context
from lmnr.opentelemetry_lib.tracing.instruments import Instruments
from lmnr.sdk.laminar import Laminar

oi = pytest.importorskip("openinference.instrumentation")


@pytest.fixture
def init_tracing(
    monkeypatch: pytest.MonkeyPatch, laminar_state: None
) -> Generator[MagicMock, None, None]:
    monkeypatch.setattr(Laminar, "_Laminar__initialized", False)
    with patch("lmnr.sdk.laminar.init_tracing") as mock:
        yield mock
    uninstall_bridges()
    set_inherit_global_context(False)


def test_bridge_blocks_conflicts_and_keeps_laminar_off_the_global_provider(
    init_tracing: MagicMock,
):
    original = oi.OITracer.start_span

    Laminar.initialize(project_api_key="test", bridges=["openinference"])

    kwargs = init_tracing.call_args.kwargs
    assert OpenInferenceBridge.conflicting_instruments <= kwargs["block_instruments"]
    assert Instruments.CLAUDE_AGENT not in kwargs["block_instruments"]
    assert kwargs["set_global_tracer_provider"] is False
    assert laminar_context._inherit_global_context is True
    assert oi.OITracer.start_span is not original
    uninstall_bridges()
    assert oi.OITracer.start_span is original


def test_arize_is_an_alias_of_openinference():
    assert resolve_bridges(["arize"]) == [get_bridge(Bridge.OPENINFERENCE)]
    assert resolve_bridges([Bridge.ARIZE, "openinference"]) == [get_bridge(Bridge.OPENINFERENCE)]
