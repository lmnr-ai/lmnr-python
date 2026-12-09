"""The openinference bridge against real openinference tracers and
`arize-otel` / `arize-phoenix-otel` providers.

Each test gets its own Laminar span processor (`laminar`) and a source
provider whose export is recorded (`source_export`).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.trace import Status, StatusCode

from lmnr.opentelemetry_lib.bridges.openinference import OpenInferenceBridge
from lmnr.opentelemetry_lib.tracing.attributes import (
    ASSOCIATION_PROPERTIES,
    SPAN_BRIDGE_NAME,
    SPAN_BRIDGE_VERSION,
    SPAN_IDS_PATH,
    SPAN_INPUT,
    SPAN_PATH,
    SPAN_TYPE,
)
from lmnr.opentelemetry_lib.utils.package_check import get_package_version

from .conftest import Laminar, RecordingExporter

oi = pytest.importorskip("openinference.instrumentation")


def _run_scenario(provider: TracerProvider) -> None:
    tracer: Any = provider.get_tracer("app")

    @tracer.tool
    def lookup(city: str) -> str:
        return "Sunny"

    with (
        oi.using_session("session-1"),
        oi.using_metadata({"team": "a"}),
        tracer.start_as_current_span("agent", openinference_span_kind="agent") as agent,
    ):
        agent.set_input("weather?")
        with tracer.start_as_current_span("llm", openinference_span_kind="llm") as llm:
            llm.set_attributes(
                {
                    "llm.model_name": "gpt-4o",
                    "llm.provider": "openai",
                    "llm.input_messages.0.message.role": "user",
                    "llm.input_messages.0.message.content": "weather?",
                    "llm.output_messages.0.message.role": "assistant",
                    "llm.output_messages.0.message.content": "Sunny",
                    "llm.token_count.prompt": 3,
                    "llm.token_count.completion": 1,
                }
            )
        _ = lookup("Paris")
        # Ends with ERROR status and no exception event.
        with tracer.start_as_current_span("failed", openinference_span_kind="chain") as failed:
            failed.set_status(Status(StatusCode.ERROR, "kaboom"))
        agent.set_output("Sunny")


def test_source_export_is_unchanged_by_the_bridge(bridge: OpenInferenceBridge, laminar: Laminar):
    from openinference.instrumentation import TracerProvider as OITracerProvider

    def export(with_bridge: bool) -> list[dict[str, Any]]:
        recorder = RecordingExporter()
        provider = OITracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(recorder))
        if with_bridge:
            assert bridge.install(laminar.context)
        try:
            _run_scenario(provider)
        finally:
            bridge.uninstall()
        return recorder.spans

    without = export(False)
    with_bridge = export(True)
    assert len(laminar.spans()) == 4
    assert with_bridge == without
    for span in with_bridge:
        assert not any(k.startswith(("lmnr.", "gen_ai.")) for k in span["attributes"])


def test_laminar_gets_translated_copies(
    bridge: OpenInferenceBridge, laminar: Laminar, oi_provider: TracerProvider
):
    assert bridge.install(laminar.context)
    _run_scenario(oi_provider)

    spans = laminar.spans()
    assert set(spans) == {"agent", "llm", "lookup", "failed"}
    version = get_package_version("openinference-instrumentation")
    for span in spans.values():
        attrs = span.attributes or {}
        assert attrs[SPAN_BRIDGE_NAME] == "openinference"
        assert attrs[SPAN_BRIDGE_VERSION] == version
        assert attrs[f"{ASSOCIATION_PROPERTIES}.session_id"] == "session-1"
        assert attrs[f"{ASSOCIATION_PROPERTIES}.metadata.team"] == "a"

    llm = spans["llm"].attributes or {}
    assert llm[SPAN_TYPE] == "LLM"
    assert list(llm[SPAN_PATH]) == ["agent", "llm"]  # pyright: ignore[reportArgumentType]
    assert len(llm[SPAN_IDS_PATH]) == 2  # pyright: ignore[reportArgumentType]
    assert json.loads(str(llm["gen_ai.input.messages"])) == [
        {"role": "user", "content": "weather?"}
    ]
    assert llm["gen_ai.usage.input_tokens"] == 3
    assert (spans["lookup"].attributes or {})[SPAN_TYPE] == "TOOL"
    assert json.loads(str((spans["agent"].attributes or {})[SPAN_INPUT])) == "weather?"

    failed = spans["failed"]
    assert [e.name for e in failed.events] == ["exception"]
    assert failed.events[0].attributes == {
        "exception.type": "Error",
        "exception.message": "kaboom",
    }


def test_instrumentor_tracer_on_a_plain_provider(
    bridge: OpenInferenceBridge, laminar: Laminar, source_export: RecordingExporter
):
    """An instrumentor given a plain SDK provider wraps its tracer in an
    `OITracer` itself; the bridge attaches to that provider."""
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(source_export))
    tracer = oi.OITracer(provider.get_tracer("openinference.instrumentation.x"), oi.TraceConfig())
    assert bridge.install(laminar.context)

    with tracer.start_as_current_span("call", openinference_span_kind="llm"):
        pass
    # A plain span on the same provider is exported to both, too.
    with provider.get_tracer("other").start_as_current_span("plain"):
        pass

    assert set(laminar.spans()) == {"call", "plain"}
    assert [s["name"] for s in source_export.spans] == ["call", "plain"]


def test_never_attaches_to_laminars_own_provider(bridge: OpenInferenceBridge, laminar: Laminar):
    tracer = oi.OITracer(laminar.provider.get_tracer("x"), oi.TraceConfig())
    assert bridge.install(laminar.context)

    with tracer.start_as_current_span("direct", openinference_span_kind="chain"):
        pass

    # Recorded once, by Laminar's own pipeline, untranslated.
    spans = laminar.exporter.get_finished_spans()
    assert [s.name for s in spans] == ["direct"]
    assert SPAN_BRIDGE_NAME not in (spans[0].attributes or {})


def test_reattaches_after_arize_replaces_its_default_processor(
    bridge: OpenInferenceBridge, laminar: Laminar, source_export: RecordingExporter
):
    arize_otel = pytest.importorskip("arize.otel")
    provider = arize_otel.TracerProvider(
        space_id="space", api_key="key", endpoint="http://127.0.0.1:1", verbose=False
    )
    tracer = provider.get_tracer("app")
    assert bridge.install(laminar.context)

    with tracer.start_as_current_span("before", openinference_span_kind="chain"):
        pass
    # Arize drops (and shuts down) every processor when the first one is added.
    provider.add_span_processor(SimpleSpanProcessor(source_export))
    with tracer.start_as_current_span("after", openinference_span_kind="chain"):
        pass

    assert set(laminar.spans()) == {"before", "after"}
    assert [s["name"] for s in source_export.spans] == ["after"]


def _arize_provider_with_span_across_wipe(
    bridge: OpenInferenceBridge, laminar: Laminar, source_export: RecordingExporter
):
    """A span that starts on Arize's provider, then ends after Arize's
    `add_span_processor` emptied the processor list it holds."""
    arize_otel = pytest.importorskip("arize.otel")
    provider = arize_otel.TracerProvider(
        space_id="space", api_key="key", endpoint="http://127.0.0.1:1", verbose=False
    )
    tracer = provider.get_tracer("app")
    assert bridge.install(laminar.context)

    span = tracer.start_span("across-wipe", openinference_span_kind="chain")
    provider.add_span_processor(SimpleSpanProcessor(source_export))
    span.end()
    return provider, tracer


def test_forwards_a_span_that_ended_during_arize_wipe_on_reattach(
    bridge: OpenInferenceBridge, laminar: Laminar, source_export: RecordingExporter
):
    _, tracer = _arize_provider_with_span_across_wipe(bridge, laminar, source_export)
    assert laminar.spans() == {}

    # The next openinference span re-attaches the bridge processor.
    with tracer.start_as_current_span("next", openinference_span_kind="chain"):
        pass

    spans = laminar.spans()
    assert set(spans) == {"across-wipe", "next"}
    attributes = spans["across-wipe"].attributes or {}
    assert attributes[SPAN_BRIDGE_NAME] == "openinference"
    assert list(attributes[SPAN_PATH]) == ["across-wipe"]  # pyright: ignore[reportArgumentType]


def test_forwards_a_span_that_ended_during_arize_wipe_on_flush_and_uninstall(
    bridge: OpenInferenceBridge, laminar: Laminar, source_export: RecordingExporter
):
    provider, _ = _arize_provider_with_span_across_wipe(bridge, laminar, source_export)
    # The provider no longer lists the bridge processor, so its own flush
    # can't reach it; Laminar's shutdown (bridge uninstall) still does.
    provider.force_flush()
    assert laminar.spans() == {}
    bridge.uninstall()
    assert set(laminar.spans()) == {"across-wipe"}


def test_arize_register(bridge: OpenInferenceBridge, laminar: Laminar):
    arize_otel = pytest.importorskip("arize.otel")
    recorder = RecordingExporter()
    provider = arize_otel.register(
        space_id="space",
        api_key="key",
        endpoint="http://127.0.0.1:1",
        set_global_tracer_provider=False,
        batch=False,
        verbose=False,
        span_processors=[SimpleSpanProcessor(recorder)],
    )
    assert bridge.install(laminar.context)
    with provider.get_tracer("app").start_as_current_span("arize", openinference_span_kind="agent"):
        pass
    provider.shutdown()

    assert set(laminar.spans()) == {"arize"}
    assert [s["name"] for s in recorder.spans] == ["arize"]


def test_phoenix_register(bridge: OpenInferenceBridge, laminar: Laminar):
    phoenix_otel = pytest.importorskip("phoenix.otel")
    recorder = RecordingExporter()
    provider = phoenix_otel.register(
        endpoint="http://127.0.0.1:1/v1/traces",
        set_global_tracer_provider=False,
        batch=False,
        verbose=False,
    )
    provider.add_span_processor(SimpleSpanProcessor(recorder))
    assert bridge.install(laminar.context)
    with provider.get_tracer("app").start_as_current_span("phoenix", openinference_span_kind="llm"):
        pass

    assert set(laminar.spans()) == {"phoenix"}
    assert [s["name"] for s in recorder.spans] == ["phoenix"]


def test_flush_through_the_source_provider_flushes_laminar(
    bridge: OpenInferenceBridge, oi_provider: TracerProvider
):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from lmnr.opentelemetry_lib.bridges import BridgeContext
    from lmnr.opentelemetry_lib.tracing.processor import LaminarSpanProcessor

    exporter = InMemorySpanExporter()
    processor = LaminarSpanProcessor(api_key="test", exporter=exporter)
    try:
        assert bridge.install(
            BridgeContext(span_processor=processor, tracer_provider=TracerProvider())
        )
        with oi_provider.get_tracer("app").start_as_current_span("batched"):
            pass
        assert exporter.get_finished_spans() == ()
        assert oi_provider.force_flush()
        assert [s.name for s in exporter.get_finished_spans()] == ["batched"]
    finally:
        processor.shutdown()


def test_uninstall_detaches_and_unpatches(
    bridge: OpenInferenceBridge, laminar: Laminar, oi_provider: TracerProvider
):
    original = oi.OITracer.start_span
    assert bridge.install(laminar.context)
    assert oi.OITracer.start_span is not original
    tracer = oi_provider.get_tracer("app")
    with tracer.start_as_current_span("on"):
        pass

    bridge.uninstall()
    assert oi.OITracer.start_span is original
    with tracer.start_as_current_span("off"):
        pass
    assert set(laminar.spans()) == {"on"}
    active: Any = oi_provider._active_span_processor
    assert len(active._span_processors) == 1
