from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any, cast

import pytest
from opentelemetry.sdk.trace import TracerProvider

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.rollout import (
    AnthropicRolloutWrapper,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.streaming import (
    build_from_streaming_response,
)


def _tool_block(block_type: str) -> dict[str, Any]:
    if block_type == "mcp_tool_use":
        return {
            "type": block_type,
            "id": "mcptoolu_1",
            "name": "search",
            "server_name": "search-server",
            "input": {"query": "lmnr"},
        }
    return {
        "type": block_type,
        "id": "srvtoolu_1",
        "name": "web_search",
        "input": {"query": "lmnr"},
    }


def _events(block_type: str):
    usage = {"input_tokens": 3, "output_tokens": 0}
    return [
        NS(type="message_start", message=NS(model="claude-x", usage=usage, id="msg_1")),
        NS(
            type="content_block_start",
            index=0,
            content_block=NS(**(_tool_block(block_type) | {"input": {}})),
        ),
        NS(
            type="content_block_delta",
            index=0,
            delta=NS(type="input_json_delta", partial_json='{"query": "lmnr"}'),
        ),
        NS(type="content_block_stop", index=0),
        NS(type="message_delta", delta=NS(stop_reason="end_turn"), usage={"output_tokens": 5}),
        NS(type="message_stop"),
    ]


@pytest.mark.parametrize("block_type", ["server_tool_use", "mcp_tool_use"])
def test_stream_server_tool_use_is_recorded(
    block_type: str,
):
    provider = TracerProvider()
    tracer = provider.get_tracer("t")
    span = tracer.start_span("anthropic.chat")
    events = _events(block_type)

    gen = build_from_streaming_response(span, cast("Any", iter(events)), None, {})
    assert gen is not None
    assert list(cast("Any", gen)) == events

    # recorded on the span object itself
    out = json.loads(cast("Any", span).attributes["gen_ai.output.messages"])
    assert out[0]["content"] == [_tool_block(block_type)]


@pytest.mark.parametrize("envelope_type", ["genAi", "raw"])
@pytest.mark.parametrize("block_type", ["server_tool_use", "mcp_tool_use"])
def test_cached_stream_replays_tool_arguments(envelope_type: str, block_type: str):
    block = _tool_block(block_type)
    message = {"role": "assistant", "content": [block]}
    if envelope_type == "genAi":
        cached = {"type": envelope_type, "model": "claude-x", "messages": [message]}
    else:
        cached = {
            "type": envelope_type,
            "response": {
                **message,
                "type": "message",
                "id": "msg_1",
                "model": "claude-x",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 5},
            },
        }

    wrapper = AnthropicRolloutWrapper()
    response = wrapper.cached_response_to_anthropic(cached)
    assert response is not None

    span = TracerProvider().get_tracer("t").start_span("anthropic.chat")
    stream = build_from_streaming_response(
        span, cast("Any", wrapper._create_cached_stream(response)), None, {}
    )
    assert stream is not None
    events = list(cast("Any", stream))
    deltas = [event.delta for event in events if event.type == "content_block_delta"]
    assert len(deltas) == 1
    assert deltas[0].type == "input_json_delta"
    assert json.loads(deltas[0].partial_json) == block["input"]
    out = json.loads(cast("Any", span).attributes["gen_ai.output.messages"])
    assert out[0]["content"] == [block]
