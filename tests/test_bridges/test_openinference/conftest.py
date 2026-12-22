"""Fixtures for the openinference bridge tests."""

from __future__ import annotations

import json
import logging
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typing_extensions import override

from lmnr.opentelemetry_lib.bridges import Bridge, BridgeContext, get_bridge
from lmnr.opentelemetry_lib.bridges.openinference import OpenInferenceBridge
from lmnr.opentelemetry_lib.tracing.processor import LaminarSpanProcessor

logging.getLogger("opentelemetry.sdk.trace.export").setLevel(logging.CRITICAL)

FIXTURES = Path(__file__).parent / "fixtures"


def load_payloads() -> dict[str, list[dict[str, Any]]]:
    """What openinference-instrumentation-openai 0.1.78 / -anthropic 3.4.0 and
    manual `OITracer` spans really recorded (`fixtures/README.md`)."""
    return json.loads((FIXTURES / "python_payloads.json").read_text())


class RecordingExporter(SpanExporter):
    """Stands in for Arize's / Phoenix's OTLP exporter. Stores attribute
    snapshots taken at export time, so a later mutation would show up."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []

    @override
    def export(self, spans: Any) -> SpanExportResult:
        for span in spans:
            readable: ReadableSpan = span
            self.spans.append(
                {
                    "name": readable.name,
                    "attributes": dict(readable.attributes or {}),
                    "events": [e.name for e in readable.events],
                    "status": readable.status.status_code.name,
                }
            )
        return SpanExportResult.SUCCESS

    @override
    def shutdown(self) -> None:
        pass


class Laminar:
    """Laminar's side of the bridge: its span processor and what it exported."""

    def __init__(self) -> None:
        self.exporter: InMemorySpanExporter = InMemorySpanExporter()
        self.processor: LaminarSpanProcessor = LaminarSpanProcessor(
            api_key="test", exporter=self.exporter, disable_batch=True
        )
        self.provider: TracerProvider = TracerProvider()
        self.provider.add_span_processor(self.processor)
        self.context: BridgeContext = BridgeContext(
            span_processor=self.processor, tracer_provider=self.provider
        )

    def spans(self) -> dict[str, ReadableSpan]:
        return {s.name: s for s in self.exporter.get_finished_spans()}


@pytest.fixture
def laminar() -> Generator[Laminar, None, None]:
    lmnr = Laminar()
    yield lmnr
    lmnr.processor.shutdown()


@pytest.fixture
def bridge() -> Generator[OpenInferenceBridge, None, None]:
    bridge = get_bridge(Bridge.OPENINFERENCE)
    assert isinstance(bridge, OpenInferenceBridge)
    bridge.uninstall()
    yield bridge
    bridge.uninstall()


@pytest.fixture
def source_export() -> RecordingExporter:
    return RecordingExporter()


@pytest.fixture
def oi_provider(source_export: RecordingExporter) -> TracerProvider:
    """An openinference `TracerProvider` (the base of Arize's and Phoenix's)
    exporting to `source_export` synchronously."""
    from openinference.instrumentation import TracerProvider as OITracerProvider

    provider = OITracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(source_export))
    return provider
