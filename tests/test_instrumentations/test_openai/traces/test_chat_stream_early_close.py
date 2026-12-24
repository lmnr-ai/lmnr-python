import json
from collections.abc import Mapping
from typing import Any, cast

import httpx2
import pytest
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionMessageParam
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai import (
    OpenAIInstrumentor,
)

MESSAGES: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Count to 3"}]


def _handler(_request: httpx2.Request) -> httpx2.Response:
    deltas: list[Mapping[str, str]] = [
        {"role": "assistant", "content": "one"},
        {"content": " two"},
        {"content": " three"},
    ]
    chunks = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-2024-08-06",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        for delta in deltas
    ]
    payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx2.Response(
        200, content=payload.encode(), headers={"content-type": "text/event-stream"}
    )


def _client() -> OpenAI:
    transport = httpx2.MockTransport(_handler)
    return OpenAI(api_key="test", http_client=httpx2.Client(transport=transport))


def _async_client() -> AsyncOpenAI:
    transport = httpx2.MockTransport(_handler)
    return AsyncOpenAI(api_key="test", http_client=httpx2.AsyncClient(transport=transport))


def _assert_partial_response(span_exporter: InMemorySpanExporter):
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["openai.chat"]
    assert spans[0].status.status_code == StatusCode.OK
    attributes = spans[0].attributes or {}
    assert attributes["gen_ai.response.id"] == "chatcmpl-1"
    assert attributes["gen_ai.response.model"] == "gpt-4o-2024-08-06"
    choices = cast(
        "list[dict[str, Any]]", json.loads(cast(str, attributes["gen_ai.output.messages"]))
    )
    assert [choice["message"]["content"] for choice in choices] == ["one two"]


def test_chat_stream_left_early(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    with _client().chat.completions.create(
        model="gpt-4o", messages=MESSAGES, stream=True
    ) as stream:
        _ = next(stream), next(stream)

    _assert_partial_response(span_exporter)


def test_chat_stream_closed_early(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = _client().chat.completions.create(model="gpt-4o", messages=MESSAGES, stream=True)
    _ = next(stream), next(stream)
    stream.close()

    _assert_partial_response(span_exporter)
    assert stream.response.is_closed


@pytest.mark.asyncio
async def test_async_chat_stream_left_early(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    async with await _async_client().chat.completions.create(
        model="gpt-4o", messages=MESSAGES, stream=True
    ) as stream:
        _ = await anext(stream), await anext(stream)

    _assert_partial_response(span_exporter)


@pytest.mark.asyncio
async def test_async_chat_stream_closed_early(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = await _async_client().chat.completions.create(
        model="gpt-4o", messages=MESSAGES, stream=True
    )
    _ = await anext(stream), await anext(stream)
    await stream.close()

    _assert_partial_response(span_exporter)
    assert stream.response.is_closed


def test_chat_stream_dropped_early(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    stream = _client().chat.completions.create(model="gpt-4o", messages=MESSAGES, stream=True)
    _ = next(stream), next(stream)
    # The stream wrapper ends its span in `__del__`.
    del stream

    _assert_partial_response(span_exporter)


def test_chat_stream_closed_after_the_end(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    with _client().chat.completions.create(
        model="gpt-4o", messages=MESSAGES, stream=True
    ) as stream:
        assert len(list(stream)) == 3
    stream.close()

    (span,) = span_exporter.get_finished_spans()
    choices = json.loads(cast(str, (span.attributes or {})["gen_ai.output.messages"]))
    assert choices[0]["message"]["content"] == "one two three"


def test_chat_stream_closed_before_the_first_chunk(
    instrumentor: OpenAIInstrumentor, span_exporter: InMemorySpanExporter
):
    _client().chat.completions.create(model="gpt-4o", messages=MESSAGES, stream=True).close()

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK
    assert "gen_ai.output.messages" not in (span.attributes or {})
