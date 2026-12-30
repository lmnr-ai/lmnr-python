from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import httpx2
import pytest
from anthropic import Anthropic, AsyncAnthropic
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic import (
    AnthropicInstrumentor,
)


def _sse(*events: tuple[str, dict[str, Any]]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


def _handler(_request: httpx2.Request) -> httpx2.Response:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 5, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hel"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "lo"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 3},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return httpx2.Response(
        200, content=_sse(*events), headers={"content-type": "text/event-stream"}
    )


def _assert_finished_ok(span_exporter: InMemorySpanExporter, expected_text: str | None) -> None:
    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["anthropic.chat"]
    assert spans[0].status.status_code == StatusCode.OK
    attributes = spans[0].attributes
    assert attributes is not None
    assert attributes["gen_ai.response.id"] == "msg_1"
    assert attributes["gen_ai.usage.input_tokens"] == 5
    assert attributes["gen_ai.usage.output_tokens"] == 1
    if expected_text is not None:
        messages = json.loads(cast(str, attributes["gen_ai.output.messages"]))
        assert messages[0]["content"] == [{"type": "text", "text": expected_text}]


@pytest.mark.parametrize(("event_count", "expected_text"), [(1, None), (4, "Hello")])
def test_stream_closed_early_ends_span(
    instrumentor: AnthropicInstrumentor,
    span_exporter: InMemorySpanExporter,
    event_count: int,
    expected_text: str | None,
):
    client = Anthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(_handler)),
    )
    stream = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    for _ in range(event_count):
        next(stream)
    stream.close()
    _assert_finished_ok(span_exporter, expected_text)


@pytest.mark.asyncio
@pytest.mark.parametrize(("event_count", "expected_text"), [(1, None), (4, "Hello")])
async def test_async_stream_closed_early_ends_span(
    instrumentor: AnthropicInstrumentor,
    span_exporter: InMemorySpanExporter,
    event_count: int,
    expected_text: str | None,
):
    client = AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_handler)),
    )
    stream = await client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    for _ in range(event_count):
        await anext(stream)
    await cast("Any", stream).aclose()  # aclose() kept for callers of the old generator return
    _assert_finished_ok(span_exporter, expected_text)


def test_stream_keeps_sdk_stream_api(
    instrumentor: AnthropicInstrumentor, span_exporter: InMemorySpanExporter
):
    client = Anthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(_handler)),
    )
    with client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    ) as stream:
        assert stream.response.status_code == 200
        for _ in range(4):
            next(stream)
    _assert_finished_ok(span_exporter, "Hello")


@pytest.mark.asyncio
async def test_async_stream_keeps_sdk_stream_api(
    instrumentor: AnthropicInstrumentor, span_exporter: InMemorySpanExporter
):
    client = AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_handler)),
    )
    async with await client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    ) as stream:
        assert stream.response.status_code == 200
        for _ in range(4):
            await anext(stream)
        await stream.close()
    _assert_finished_ok(span_exporter, "Hello")


def _assert_failed_with_partial_data(span_exporter: InMemorySpanExporter, error_type: str) -> None:
    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["anthropic.chat"]
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert [e.name for e in span.events] == ["exception"]
    attributes = span.attributes
    assert attributes is not None
    assert attributes["error.type"] == error_type
    assert attributes["gen_ai.response.id"] == "msg_1"
    assert attributes["gen_ai.usage.input_tokens"] == 5
    messages = json.loads(cast(str, attributes["gen_ai.output.messages"]))
    assert messages[0]["content"] == [{"type": "text", "text": "Hello"}]


@pytest.mark.parametrize("error", [ValueError("boom"), KeyboardInterrupt("boom")])
def test_stream_left_by_exception_keeps_partial_data(
    instrumentor: AnthropicInstrumentor,
    span_exporter: InMemorySpanExporter,
    error: BaseException,
):
    client = Anthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(_handler)),
    )
    with (
        pytest.raises(type(error), match="boom"),
        client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        ) as stream,
    ):
        for _ in range(4):
            next(stream)
        raise error
    _assert_failed_with_partial_data(span_exporter, type(error).__name__)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ValueError("boom"), asyncio.CancelledError("boom")])
async def test_async_stream_left_by_exception_keeps_partial_data(
    instrumentor: AnthropicInstrumentor,
    span_exporter: InMemorySpanExporter,
    error: BaseException,
):
    client = AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_handler)),
    )
    with pytest.raises(type(error), match="boom"):
        async with await client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        ) as stream:
            for _ in range(4):
                await anext(stream)
            raise error
    _assert_failed_with_partial_data(span_exporter, type(error).__name__)
