"""Unit tests configuration module."""

import os
from collections.abc import Generator

import httpx2
import pytest
from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai import (
    OpenAIInstrumentor,
)


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch):
    if not os.getenv("OPENAI_API_KEY"):
        monkeypatch.setenv("OPENAI_API_KEY", "test_api_key")
    if not os.getenv("AZURE_OPENAI_API_KEY"):
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test_azure_api_key")
    if not os.getenv("AZURE_OPENAI_ENDPOINT"):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://traceloop-stg.openai.azure.com/")


@pytest.fixture
def openai_client():
    return OpenAI()


def _invalid_api_key(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        401,
        json={
            "error": {
                "message": "Incorrect API key provided: invalid. You can find your API key at "
                + "https://platform.openai.com/account/api-keys.",
                "type": "invalid_request_error",
                "param": None,
                "code": "invalid_api_key",
            }
        },
    )


@pytest.fixture
def unauthorized_openai_client():
    """Answers every request with OpenAI's 401 (no network, no cassette)."""
    transport = httpx2.MockTransport(_invalid_api_key)
    return OpenAI(api_key="invalid", http_client=httpx2.Client(transport=transport))


@pytest.fixture
def unauthorized_async_openai_client():
    transport = httpx2.MockTransport(_invalid_api_key)
    return AsyncOpenAI(api_key="invalid", http_client=httpx2.AsyncClient(transport=transport))


@pytest.fixture
def vllm_openai_client():
    return OpenAI(base_url="http://localhost:8000/v1")


@pytest.fixture
def azure_openai_client():
    return AzureOpenAI(
        api_version="2024-02-01",
    )


@pytest.fixture
def async_azure_openai_client():
    return AsyncAzureOpenAI(
        api_version="2024-02-01",
    )


@pytest.fixture
def async_openai_client():
    return AsyncOpenAI()


@pytest.fixture
def async_vllm_openai_client():
    return AsyncOpenAI(base_url="http://localhost:8000/v1")


@pytest.fixture(scope="session", name="tracer_provider")
def fixture_tracer_provider(span_exporter: InMemorySpanExporter) -> TracerProvider:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider


@pytest.fixture(scope="function")
def instrumentor(tracer_provider: TracerProvider) -> Generator[OpenAIInstrumentor]:
    instrumentor = OpenAIInstrumentor()
    was_already_instrumented = instrumentor.is_instrumented_by_opentelemetry
    if not was_already_instrumented:
        instrumentor.instrument(
            tracer_provider=tracer_provider,
        )

    yield instrumentor

    # Only uninstrument if we instrumented it ourselves
    if not was_already_instrumented and instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()


@pytest.fixture(scope="module")
def vcr_config():
    return {"filter_headers": ["authorization", "api-key"]}
