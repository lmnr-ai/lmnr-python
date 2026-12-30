import asyncio
import json
from collections.abc import Mapping

import httpx2
import pytest
from openai import APIError, AsyncOpenAI, OpenAI
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai import (
    OpenAIInstrumentor,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai.shared.completion_wrappers import (
    CompletionStream,
)

ERROR = {"error": {"message": "stream failed", "type": "server_error"}}


def _sse(*events: Mapping[str, object]) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


def _chat_handler(_request: httpx2.Request) -> httpx2.Response:
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}],
    }
    return httpx2.Response(
        200,
        content=_sse(chunk, ERROR),
        headers={"content-type": "text/event-stream"},
    )


def _completion_handler(_request: httpx2.Request) -> httpx2.Response:
    chunk = {
        "id": "cmpl-1",
        "object": "text_completion",
        "created": 1,
        "model": "gpt-3.5-turbo-instruct",
        "choices": [{"index": 0, "text": "Hel", "finish_reason": None}],
    }
    return httpx2.Response(
        200,
        content=_sse(chunk, ERROR),
        headers={"content-type": "text/event-stream"},
    )


def _client(handler) -> OpenAI:
    return OpenAI(
        api_key="test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )


def _async_client(handler) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )


def _assert_errored(span_exporter: InMemorySpanExporter, name: str):
    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == [name]
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert (span.attributes or {})["error.type"] == "APIError"
    assert [e.name for e in span.events if e.name == "exception"] == ["exception"]


def test_chat_stream_error_records_error(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = _client(_chat_handler).chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    with pytest.raises(APIError):
        for _ in stream:
            pass
    _assert_errored(span_exporter, "openai.chat")


@pytest.mark.asyncio
async def test_async_chat_stream_error_records_error(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = await _async_client(_chat_handler).chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    with pytest.raises(APIError):
        async for _ in stream:
            pass
    _assert_errored(span_exporter, "openai.chat")


def test_completion_stream_error_records_error(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = _client(_completion_handler).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", stream=True
    )
    with pytest.raises(APIError):
        for _ in stream:
            pass
    _assert_errored(span_exporter, "openai.completion")


@pytest.mark.asyncio
async def test_async_completion_stream_error_records_error(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = await _async_client(_completion_handler).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", stream=True
    )
    with pytest.raises(APIError):
        async for _ in stream:
            pass
    _assert_errored(span_exporter, "openai.completion")


def _completion_ok_handler(_request: httpx2.Request) -> httpx2.Response:
    chunks = [
        {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": text, "finish_reason": None}],
        }
        for text in ("Hel", "lo")
    ]
    return httpx2.Response(
        200,
        content=_sse(*chunks),
        headers={"content-type": "text/event-stream"},
    )


def _assert_completion_span(span_exporter: InMemorySpanExporter, text: str):
    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["openai.completion"]
    assert spans[0].status.status_code == StatusCode.OK
    output = json.loads(str((spans[0].attributes or {})["gen_ai.output.messages"]))
    assert output[0]["text"] == text


def test_completion_stream_context_manager(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    with _client(_completion_ok_handler).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", stream=True
    ) as stream:
        assert stream.response.status_code == 200
        assert [c.choices[0].text for c in stream] == ["Hel", "lo"]

    _assert_completion_span(span_exporter, "Hello")


@pytest.mark.asyncio
async def test_async_completion_stream_context_manager(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    async with await _async_client(_completion_ok_handler).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", stream=True
    ) as stream:
        assert stream.response.status_code == 200
        assert [c.choices[0].text async for c in stream] == ["Hel", "lo"]

    _assert_completion_span(span_exporter, "Hello")


def test_completion_stream_early_close_ends_span(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = _client(_completion_ok_handler).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", stream=True
    )
    next(iter(stream))
    stream.close()

    _assert_completion_span(span_exporter, "Hel")


@pytest.mark.asyncio
async def test_async_completion_stream_early_close_ends_span(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = await _async_client(_completion_ok_handler).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", stream=True
    )
    await anext(aiter(stream))
    await stream.close()

    _assert_completion_span(span_exporter, "Hel")


def test_completion_stream_context_exit_exception_records_error(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    with (
        pytest.raises(RuntimeError, match="boom"),
        _client(_completion_ok_handler).completions.create(
            model="gpt-3.5-turbo-instruct", prompt="hi", stream=True
        ) as stream,
    ):
        next(iter(stream))
        raise RuntimeError("boom")

    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["openai.completion"]
    assert spans[0].status.status_code == StatusCode.ERROR
    assert (spans[0].attributes or {})["error.type"] == "RuntimeError"


@pytest.mark.asyncio
async def test_async_completion_stream_cancelled_records_error(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    async def _gen():
        yield {
            "id": "cmpl-1",
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": "Hel"}],
        }
        raise asyncio.CancelledError()

    tracer = trace.get_tracer(__name__)
    span = tracer.start_span("openai.completion")
    stream = CompletionStream(span, _gen())

    with pytest.raises(asyncio.CancelledError):
        async with stream:
            async for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["openai.completion"]
    assert spans[0].status.status_code == StatusCode.ERROR
    assert (spans[0].attributes or {})["error.type"] == "CancelledError"


def test_completion_stream_sync_generator_close_and_exit(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    closed = False

    def _gen():
        nonlocal closed
        try:
            yield {
                "id": "cmpl-1",
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"index": 0, "text": "Hel"}],
            }
        finally:
            closed = True

    tracer = trace.get_tracer(__name__)
    span = tracer.start_span("openai.completion")
    with CompletionStream(span, _gen()) as stream:
        next(iter(stream))

    assert closed
    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["openai.completion"]
    assert spans[0].status.status_code == StatusCode.OK


@pytest.mark.asyncio
async def test_completion_stream_async_generator_close_and_aexit(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    closed = False

    async def _gen():
        nonlocal closed
        try:
            yield {
                "id": "cmpl-1",
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"index": 0, "text": "Hel"}],
            }
        finally:
            closed = True

    tracer = trace.get_tracer(__name__)
    span = tracer.start_span("openai.completion")
    stream = CompletionStream(span, _gen())
    await anext(aiter(stream))
    await stream.close()

    assert closed
    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["openai.completion"]
    assert spans[0].status.status_code == StatusCode.OK
