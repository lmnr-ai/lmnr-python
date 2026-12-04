import asyncio
import json
from typing import Any, cast
from unittest.mock import patch

import httpx2
import pytest
from openai import AsyncOpenAI, AuthenticationError, OpenAI
from openai.types.chat import ChatCompletionUserMessageParam
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)
from openai.types.chat.chat_completion_message_tool_call import Function
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai import (
    OpenAIInstrumentor,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai.utils import (
    is_reasoning_supported,
)

from .utils import (
    assert_request_contains_tracecontext,
    single_request_to_path,
    spy_decorator,
)


@pytest.mark.vcr
def test_chat(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    _result = openai_client.chat.completions.create(
        model="gpt-5-nano",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        service_tier="default",
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert input_messages[0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = json.loads(cast(str, attributes["gen_ai.output.messages"]))
    assert output_messages[0]["message"]["content"]
    assert attributes.get("gen_ai.request.base_url") == "https://api.openai.com/v1/"
    assert attributes.get("llm.is_streaming") is False
    assert attributes.get("gen_ai.response.id") == "chatcmpl-CdGqqj1iK4R9EgoAo2k2ZvzxgmgGt"
    assert attributes.get("openai.request.service_tier") == "default"
    assert attributes.get("openai.response.service_tier") == "default"


@pytest.mark.vcr
def test_chat_tool_calls(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    _ = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {
                            "name": "get_current_weather",
                            "arguments": '{"location": "San Francisco"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "1",
                "content": "The weather in San Francisco is 70 degrees and sunny.",
            },
        ],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert "content" not in input_messages[0]
    assert input_messages[0]["tool_calls"][0]["function"]["name"] == "get_current_weather"
    assert (
        input_messages[0]["tool_calls"][0]["function"]["arguments"]
        == '{"location": "San Francisco"}'
    )

    assert input_messages[1]["content"] == "The weather in San Francisco is 70 degrees and sunny."
    assert input_messages[1]["tool_call_id"] == "1"
    assert attributes.get("gen_ai.response.id") == "chatcmpl-9gKNZbUWSC4s2Uh2QfVV7PYiqWIuH"


@pytest.mark.vcr
def test_chat_pydantic_based_tool_calls(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    _ = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {  # pyright: ignore[reportArgumentType]
                "role": "assistant",
                "tool_calls": [
                    ChatCompletionMessageFunctionToolCall(
                        id="1",
                        type="function",
                        function=Function(
                            name="get_current_weather", arguments='{"location": "San Francisco"}'
                        ),
                    )
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "1",
                "content": "The weather in San Francisco is 70 degrees and sunny.",
            },
        ],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}

    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert "content" not in input_messages[0]
    assert input_messages[0]["tool_calls"][0]["function"]["name"] == "get_current_weather"
    assert (
        input_messages[0]["tool_calls"][0]["function"]["arguments"]
        == '{"location": "San Francisco"}'
    )

    assert input_messages[1]["content"] == "The weather in San Francisco is 70 degrees and sunny."
    assert input_messages[1]["tool_call_id"] == "1"
    assert attributes.get("gen_ai.response.id") == "chatcmpl-9lvGJKrBUPeJjHi3KKSEbGfcfomOP"


@pytest.mark.vcr
def test_chat_streaming(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    response = openai_client.chat.completions.create(
        model="gpt-5-nano",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        stream=True,
        service_tier="default",
    )

    chunk_count = 0
    for _ in response:
        chunk_count += 1

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert input_messages[0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = json.loads(cast(str, attributes["gen_ai.output.messages"]))
    assert output_messages[0]["message"]["content"]
    assert attributes.get("gen_ai.request.base_url") == "https://api.openai.com/v1/"
    assert attributes.get("llm.is_streaming") is True

    events = open_ai_span.events
    assert len(events) == chunk_count

    assert attributes.get("gen_ai.response.id") == "chatcmpl-CdGr0EeaCKMNoLQ4cH79NjnMpgckv"
    assert attributes.get("openai.request.service_tier") == "default"
    assert attributes.get("openai.response.service_tier") == "default"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_chat_async_streaming(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
):
    response = await async_openai_client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        stream=True,
    )

    chunk_count = 0
    async for _ in response:
        chunk_count += 1

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert input_messages[0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = json.loads(cast(str, attributes["gen_ai.output.messages"]))
    assert output_messages[0]["message"]["content"]
    assert attributes.get("gen_ai.request.base_url") == "https://api.openai.com/v1/"
    assert attributes.get("llm.is_streaming") is True

    events = open_ai_span.events
    assert len(events) == chunk_count

    assert attributes.get("gen_ai.response.id") == "chatcmpl-CdGt5qCx5Rzql1NaxAplDRwFojACg"


@pytest.mark.vcr
def test_with_asyncio_run(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
):
    _ = asyncio.run(
        async_openai_client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        )
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    assert attributes.get("gen_ai.response.id") == "chatcmpl-CdGt66e4DLUiaHScvU4EpKsSU0sCu"


@pytest.mark.vcr
def test_chat_context_propagation(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    vllm_openai_client: OpenAI,
):
    send_spy = spy_decorator(httpx2.Client.send)
    with patch.object(httpx2.Client, "send", send_spy):
        _ = vllm_openai_client.chat.completions.create(
            model="meta-llama/Llama-3.2-1B-Instruct",
            messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    assert attributes.get("gen_ai.response.id") == "chat-43f4347c3299481e9704ab77439fbdb8"
    request = single_request_to_path(send_spy.mock, "/v1/chat/completions")  # pyright: ignore[reportFunctionMemberAccess]

    assert_request_contains_tracecontext(request, cast(Any, open_ai_span))


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_chat_async_context_propagation(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    async_vllm_openai_client: AsyncOpenAI,
):
    send_spy = spy_decorator(httpx2.AsyncClient.send)
    with patch.object(httpx2.AsyncClient, "send", send_spy):
        _ = await async_vllm_openai_client.chat.completions.create(
            model="meta-llama/Llama-3.2-1B-Instruct",
            messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    assert attributes.get("gen_ai.response.id") == "chat-4db07f02ecae49cbafe1d359db1650df"
    request = single_request_to_path(send_spy.mock, "/v1/chat/completions")  # pyright: ignore[reportFunctionMemberAccess]

    assert_request_contains_tracecontext(request, cast(Any, open_ai_span))


@pytest.mark.vcr
def test_chat_history_message_dict(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    first_user_message: ChatCompletionUserMessageParam = {
        "role": "user",
        "content": "Generate a random noun in Korean. Respond with just that word.",
    }
    second_user_message: ChatCompletionUserMessageParam = {
        "role": "user",
        "content": "Now, generate a sentence using the word you just gave me.",
    }
    first_response = openai_client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[first_user_message],
    )

    second_response = openai_client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[
            first_user_message,
            {
                "role": "assistant",
                "content": first_response.choices[0].message.content,
            },
            second_user_message,
        ],
    )

    spans = span_exporter.get_finished_spans()

    assert len(spans) == 2
    first_span = spans[0]
    first_attributes = first_span.attributes or {}
    assert first_span.name == "openai.chat"
    first_input = json.loads(cast(str, first_attributes["gen_ai.input.messages"]))
    assert first_input[0]["content"] == first_user_message["content"]
    assert first_input[0]["role"] == first_user_message["role"]
    first_output = json.loads(cast(str, first_attributes["gen_ai.output.messages"]))
    assert first_output[0]["message"]["content"] == first_response.choices[0].message.content
    assert first_output[0]["message"]["role"] == "assistant"

    second_span = spans[1]
    second_attributes = second_span.attributes or {}
    assert second_span.name == "openai.chat"
    second_input = json.loads(cast(str, second_attributes["gen_ai.input.messages"]))
    assert second_input[0]["content"] == first_user_message["content"]
    second_output = json.loads(cast(str, second_attributes["gen_ai.output.messages"]))
    assert second_output[0]["message"]["content"] == second_response.choices[0].message.content
    assert second_input[1]["content"] == first_response.choices[0].message.content
    assert second_input[1]["role"] == "assistant"
    assert second_input[2]["content"] == second_user_message["content"]
    assert second_input[2]["role"] == "user"


@pytest.mark.vcr
def test_chat_history_message_pydantic(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    first_user_message: ChatCompletionUserMessageParam = {
        "role": "user",
        "content": "Generate a random noun in Korean. Respond with just that word.",
    }
    second_user_message: ChatCompletionUserMessageParam = {
        "role": "user",
        "content": "Now, generate a sentence using the word you just gave me.",
    }
    first_response = openai_client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[first_user_message],
    )

    second_response = openai_client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[
            first_user_message,
            first_response.choices[0].message,  # pyright: ignore[reportArgumentType]
            second_user_message,
        ],
    )

    spans = span_exporter.get_finished_spans()

    assert len(spans) == 2
    first_span = spans[0]
    first_attributes = first_span.attributes or {}
    assert first_span.name == "openai.chat"
    first_input = json.loads(cast(str, first_attributes["gen_ai.input.messages"]))
    assert first_input[0]["content"] == first_user_message["content"]
    assert first_input[0]["role"] == first_user_message["role"]
    first_output = json.loads(cast(str, first_attributes["gen_ai.output.messages"]))
    assert first_output[0]["message"]["content"] == first_response.choices[0].message.content
    assert first_output[0]["message"]["role"] == "assistant"

    second_span = spans[1]
    second_attributes = second_span.attributes or {}
    assert second_span.name == "openai.chat"
    second_input = json.loads(cast(str, second_attributes["gen_ai.input.messages"]))
    assert second_input[0]["content"] == first_user_message["content"]
    second_output = json.loads(cast(str, second_attributes["gen_ai.output.messages"]))
    assert second_output[0]["message"]["content"] == second_response.choices[0].message.content
    assert second_input[1]["content"] == first_response.choices[0].message.content
    assert second_input[1]["role"] == "assistant"
    assert second_input[2]["content"] == second_user_message["content"]
    assert second_input[2]["role"] == "user"


@pytest.mark.vcr
@pytest.mark.skipif(
    not is_reasoning_supported(),
    reason="Reasoning is not supported in older OpenAI library versions",
)
def test_chat_reasoning(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    _ = openai_client.chat.completions.create(
        model="gpt-5-nano",
        messages=[{"role": "user", "content": "Count r's in strawberry"}],
        reasoning_effort="low",
    )
    spans = span_exporter.get_finished_spans()
    assert len(spans) >= 1
    span = spans[-1]
    attributes = span.attributes or {}
    assert attributes["gen_ai.request.reasoning.level"] == "low"
    assert cast(int, attributes["gen_ai.usage.reasoning.output_tokens"]) > 0


def test_chat_exception(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    openai_client.api_key = "invalid"
    with pytest.raises(AuthenticationError):
        _ = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert input_messages[0]["content"] == "Tell me a joke about opentelemetry"
    assert attributes.get("gen_ai.request.base_url") == "https://api.openai.com/v1/"
    assert attributes.get("llm.is_streaming") is False
    assert open_ai_span.status.status_code == StatusCode.ERROR
    assert (open_ai_span.status.description or "").startswith("Error code: 401")
    events = open_ai_span.events
    assert len(events) == 1
    event = events[0]
    event_attributes = event.attributes or {}
    assert event.name == "exception"
    assert event_attributes["exception.type"] == "openai.AuthenticationError"
    assert cast(str, event_attributes["exception.message"]).startswith("Error code: 401")
    assert attributes.get("error.type") == "AuthenticationError"
    assert "Traceback (most recent call last):" in cast(
        str, event_attributes["exception.stacktrace"]
    )
    assert "openai.AuthenticationError" in cast(str, event_attributes["exception.stacktrace"])
    assert "Incorrect API key provided" in cast(str, event_attributes["exception.stacktrace"])


@pytest.mark.asyncio
async def test_chat_async_exception(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
):
    async_openai_client.api_key = "invalid"
    with pytest.raises(AuthenticationError):
        _ = await async_openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert input_messages[0]["content"] == "Tell me a joke about opentelemetry"
    assert attributes.get("gen_ai.request.base_url") == "https://api.openai.com/v1/"
    assert attributes.get("llm.is_streaming") is False
    assert open_ai_span.status.status_code == StatusCode.ERROR
    assert (open_ai_span.status.description or "").startswith("Error code: 401")
    events = open_ai_span.events
    assert len(events) == 1
    event = events[0]
    event_attributes = event.attributes or {}
    assert event.name == "exception"
    assert event_attributes["exception.type"] == "openai.AuthenticationError"
    assert cast(str, event_attributes["exception.message"]).startswith("Error code: 401")
    assert "Traceback (most recent call last):" in cast(
        str, event_attributes["exception.stacktrace"]
    )
    assert "openai.AuthenticationError" in cast(str, event_attributes["exception.stacktrace"])
    assert "Incorrect API key provided" in cast(str, event_attributes["exception.stacktrace"])
    assert attributes.get("error.type") == "AuthenticationError"


@pytest.mark.vcr
def test_chat_streaming_not_consumed(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    """Test that streaming responses are properly instrumented even when not consumed"""

    # Create streaming response but don't consume it
    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        stream=True,
    )

    # Don't consume the response - this should still create proper traces and metrics
    del response

    # Force garbage collection to trigger cleanup
    import gc

    _ = gc.collect()

    spans = span_exporter.get_finished_spans()

    assert len(spans) == 1
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    assert open_ai_span.name == "openai.chat"

    # Verify span was properly closed
    assert open_ai_span.status.status_code == StatusCode.OK
    assert open_ai_span.end_time is not None
    assert (open_ai_span.end_time or 0) > (open_ai_span.start_time or 0)

    assert attributes.get("gen_ai.request.model") == "gpt-3.5-turbo"
    assert attributes.get("llm.is_streaming") is True

    input_messages = json.loads(cast(str, attributes["gen_ai.input.messages"]))
    assert input_messages[0]["content"] == "Tell me a joke about opentelemetry"
    assert input_messages[0]["role"] == "user"


@pytest.mark.vcr
def test_chat_streaming_partial_consumption(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    """Test that streaming responses are properly instrumented when partially consumed"""

    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Count to 5"}],
        stream=True,
    )

    # Consume only the first chunk
    first_chunk = next(iter(response))
    assert first_chunk is not None

    del response

    import gc

    _ = gc.collect()

    spans = span_exporter.get_finished_spans()

    assert len(spans) == 1
    open_ai_span = spans[0]
    attributes = open_ai_span.attributes or {}
    assert open_ai_span.name == "openai.chat"

    assert open_ai_span.status.status_code == StatusCode.OK
    assert open_ai_span.end_time is not None

    assert attributes.get("gen_ai.request.model") == "gpt-3.5-turbo"
    assert attributes.get("llm.is_streaming") is True

    # Should have at least one event from the consumed chunk
    events = open_ai_span.events
    assert len(events) >= 1


@pytest.mark.vcr
def test_chat_streaming_exception_during_consumption(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    """Test that streaming responses handle exceptions during consumption properly"""

    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Tell me a short story"}],
        stream=True,
    )

    # Simulate exception during consumption
    count = 0
    try:
        for _chunk in response:
            count += 1
            if count == 2:  # Interrupt after second chunk
                raise RuntimeError("Simulated interruption")
    except Exception as e:
        # Force cleanup by deleting the response object
        del response
        import gc

        _ = gc.collect()
        # Re-raise to verify the exception was caught
        assert "Simulated interruption" in str(e)

    spans = span_exporter.get_finished_spans()

    assert len(spans) == 1
    open_ai_span = spans[0]
    assert open_ai_span.name == "openai.chat"

    # Verify span was properly closed (status should be OK since exception was in user code, not in our iterator)
    assert open_ai_span.status.status_code == StatusCode.OK
    assert open_ai_span.end_time is not None

    # Should have events from the consumed chunks before exception
    events = open_ai_span.events
    assert len(events) >= 2  # At least 2 chunk events before exception


@pytest.mark.vcr
def test_chat_streaming_memory_leak_prevention(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
):
    """Test that creating many streams without consuming them doesn't cause memory leaks"""
    import gc
    import weakref

    initial_spans = len(span_exporter.get_finished_spans())

    # Create a stream without consuming it
    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        stream=True,
    )

    # Create weak reference to track if object is garbage collected
    weak_ref = weakref.ref(response)

    del response

    _ = gc.collect()

    # Verify object was garbage collected
    assert weak_ref() is None, "Stream object was not garbage collected"

    # Verify span was properly closed
    final_spans = span_exporter.get_finished_spans()
    new_spans = len(final_spans) - initial_spans
    assert new_spans == 1, f"Expected 1 new span, got {new_spans}"

    # Verify span is properly closed
    span = final_spans[-1]
    assert span.name == "openai.chat"
    assert span.status.status_code == StatusCode.OK
    assert span.end_time is not None


def _unindexed_tool_call_stream() -> bytes:
    """Gemini's OpenAI-compatible API streams each parallel call whole, without `index`."""

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        payload = {
            "id": "chatcmpl-unindexed",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gemini-3.5-flash",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    def call(call_id: str, city: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
                }
            ],
        }

    return (
        chunk(call("call_1", "Paris"))
        + chunk(call("call_2", "Tokyo"))
        + chunk({"role": "assistant"}, "stop")
        + "data: [DONE]\n\n"
    ).encode()


def test_chat_streaming_tool_calls_without_index(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
):
    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_unindexed_tool_call_stream(),
        )
    )
    client = OpenAI(
        base_url="http://gemini.test/v1",
        api_key="test_api_key",
        http_client=httpx2.Client(transport=transport),
    )

    response = client.chat.completions.create(
        model="gemini-3.5-flash",
        messages=[{"role": "user", "content": "Weather in Paris and Tokyo?"}],
        stream=True,
    )
    chunks = list(response)

    assert len(chunks) == 3

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["openai.chat"]
    attributes = spans[0].attributes or {}
    output_messages = json.loads(cast(str, attributes["gen_ai.output.messages"]))
    tool_calls = output_messages[0]["message"]["tool_calls"]
    assert [(tc["id"], tc["function"]["arguments"]) for tc in tool_calls] == [
        ("call_1", '{"city": "Paris"}'),
        ("call_2", '{"city": "Tokyo"}'),
    ]


def _reasoning_stream_with_trailing_usage(reasoning_key: str) -> bytes:
    """OpenAI-compatible stream emitting reasoning deltas and a trailing usage chunk without id/model."""

    def chunk(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    return (
        chunk(
            {
                "id": "chatcmpl-reason-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen3:8b",
                "service_tier": "default",
                "system_fingerprint": "fp_reason_1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", reasoning_key: "Let me think"},
                        "finish_reason": None,
                    }
                ],
            }
        )
        + chunk(
            {
                "id": "chatcmpl-reason-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen3:8b",
                "choices": [
                    {
                        "index": 0,
                        "delta": {reasoning_key: " step by step."},
                        "finish_reason": None,
                    }
                ],
            }
        )
        + chunk(
            {
                "id": "chatcmpl-reason-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen3:8b",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "42"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )
        + chunk(
            {
                "id": "",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            }
        )
        + "data: [DONE]\n\n"
    ).encode()


@pytest.mark.parametrize("reasoning_key", ["reasoning_content", "reasoning", "thinking"])
def test_chat_streaming_reasoning_and_trailing_usage_chunk(
    instrumentor: OpenAIInstrumentor,
    span_exporter: InMemorySpanExporter,
    reasoning_key: str,
):
    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_reasoning_stream_with_trailing_usage(reasoning_key),
        )
    )
    client = OpenAI(
        base_url="http://ollama.test/v1",
        api_key="test_api_key",
        http_client=httpx2.Client(transport=transport),
    )

    response = client.chat.completions.create(
        model="qwen3:8b",
        messages=[{"role": "user", "content": "What is 6 * 7?"}],
        stream=True,
    )
    chunks = list(response)

    assert len(chunks) == 4

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["openai.chat"]
    attributes = spans[0].attributes or {}
    output_messages = json.loads(cast(str, attributes["gen_ai.output.messages"]))
    message = output_messages[0]["message"]
    assert message["role"] == "assistant"
    assert message["content"] == "42"
    assert message["reasoning_content"] == "Let me think step by step."
    assert attributes.get("gen_ai.response.id") == "chatcmpl-reason-1"
    assert attributes.get("gen_ai.response.model") == "qwen3:8b"
    assert attributes.get("openai.response.service_tier") == "default"
    assert attributes.get("openai.response.system_fingerprint") == "fp_reason_1"
    assert attributes.get("gen_ai.usage.input_tokens") == 10
    assert attributes.get("gen_ai.usage.output_tokens") == 20
