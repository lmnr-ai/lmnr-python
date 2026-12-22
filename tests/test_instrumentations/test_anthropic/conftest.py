"""Unit tests configuration module."""

import os
from collections.abc import Generator

import pytest
from anthropic import Anthropic, AsyncAnthropic
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic import (
    AnthropicInstrumentor,
)


@pytest.fixture(scope="function", name="tracer_provider")
def fixture_tracer_provider(span_exporter: InMemorySpanExporter) -> TracerProvider:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider


@pytest.fixture
def anthropic_client() -> Anthropic:
    return Anthropic()


@pytest.fixture
def async_anthropic_client() -> AsyncAnthropic:
    return AsyncAnthropic()


@pytest.fixture(scope="function")
def instrumentor(tracer_provider: TracerProvider) -> Generator[AnthropicInstrumentor]:
    instrumentor = AnthropicInstrumentor()
    was_already_instrumented = instrumentor.is_instrumented_by_opentelemetry
    if not was_already_instrumented:
        instrumentor.instrument(
            tracer_provider=tracer_provider,
        )

    yield instrumentor

    # Only uninstrument if we instrumented it ourselves: the session's
    # `Laminar.initialize` already instrumented it for every later test.
    if not was_already_instrumented and instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch):
    # An empty key (some shells export one) counts as unset.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test_api_key")


@pytest.fixture(scope="module")
def vcr_config() -> dict[str, list[str]]:
    # `authorization` too: an OAuth-style key (`sk-ant-...` bearer) is sent there
    return {"filter_headers": ["x-api-key", "authorization"]}
