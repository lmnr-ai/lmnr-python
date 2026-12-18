import asyncio
import base64
import json
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from importlib.metadata import version
from typing import Any, cast

import litellm
import pytest
from litellm.responses.streaming_iterator import SyncResponsesAPIStreamingIterator
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext
from pydantic import BaseModel
from typing_extensions import override

from lmnr import Laminar, LaminarLiteLLMCallback
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.litellm.wrappers.completions import (
    process_completion_response,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.litellm.wrappers.completions.streaming import (
    process_completion_async_streaming_response,
    process_completion_streaming_response,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.litellm.wrappers.responses import (
    process_responses_response,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.litellm.wrappers.responses.streaming import (
    process_responses_async_streaming_response,
    process_responses_streaming_response,
)
from lmnr.version import __version__


def _ctx(span: ReadableSpan) -> SpanContext:
    ctx = span.get_span_context()
    assert ctx is not None
    return ctx


class Event(BaseModel):
    name: str
    people: list[str]
    dayOfWeek: str


schema = {
    "type": "json_schema",
    "json_schema": {
        "name": "event",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "title": "Event",
            "properties": {
                "name": {"type": "string", "description": "The name of the event"},
                "people": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "description": "The name of the person attending the event",
                    },
                },
                "dayOfWeek": {
                    "type": "string",
                    "description": "The day of the week the event is on",
                },
            },
            "required": ["name", "people", "dayOfWeek"],
        },
    },
}

tools = [
    {
        "type": "function",
        "name": "get_weather",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Location of the weather to get, e.g. San Francisco, CA or Paris, France",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "name": "get_news",
        "function": {
            "name": "get_news",
            "description": "Get the latest news for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Location of the news to get, e.g. San Francisco, CA or Paris, France",
                    }
                },
                "required": ["location"],
            },
        },
    },
]

responses_tools = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "Location of the weather to get, e.g. San Francisco, CA or Paris, France",
                }
            },
            "required": ["location"],
        },
    },
    {
        "type": "function",
        "name": "get_news",
        "description": "Get the latest news for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "Location of the news to get, e.g. San Francisco, CA or Paris, France",
                }
            },
            "required": ["location"],
        },
    },
]


def check_span_has_basic_attributes(span: ReadableSpan):
    assert (span.attributes or {})["lmnr.span.instrumentation_source"] == "python"
    assert (span.attributes or {})["lmnr.span.sdk_version"] == __version__
    assert (span.attributes or {})["lmnr.span.instrumentation_scope.name"] == "litellm"
    assert (span.attributes or {})["lmnr.span.instrumentation_scope.version"] == version("litellm")


def is_encoded_litellm_response_id(response_id: str) -> bool:
    """
    Check if a response ID is base64-encoded by litellm.

    Encoded IDs will have base64 characters after 'resp_' prefix and
    can be successfully decoded to contain semicolons.
    """
    if not response_id.startswith("resp_"):
        return False

    cleaned_id = response_id.replace("resp_", "")
    try:
        decoded = base64.b64decode(cleaned_id.encode("utf-8")).decode("utf-8")
        # Litellm encoded IDs contain semicolons separating the parts
        return ";" in decoded
    except Exception:
        return False


def extract_original_response_id(response_id: str) -> str:
    """
    Extract the original response ID from a litellm-encoded response ID.

    If the ID is not encoded, returns it as-is.
    Format: resp_<base64_of_"litellm:custom_llm_provider:{};model_id:{};response_id:{}">
    """
    if not is_encoded_litellm_response_id(response_id):
        return response_id

    cleaned_id = response_id.replace("resp_", "")
    decoded = base64.b64decode(cleaned_id.encode("utf-8")).decode("utf-8")

    # Parse format: litellm:custom_llm_provider:{};model_id:{};response_id:{}
    parts = decoded.split(";")
    if len(parts) >= 3:
        response_part = parts[2]
        return response_part.replace("response_id:", "")

    return response_id


@pytest.mark.vcr
def test_litellm_completion_basic(span_exporter: InMemorySpanExporter):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = litellm.completion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == cast(
        litellm.ModelResponse, response
    ).id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 8
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 8
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 16
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": "The capital of France is **Paris**.",
            "tool_calls": None,
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the capital of France?",
        }
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


def test_litellm_completion_activates_span_for_otel_callbacks(
    span_exporter: InMemorySpanExporter,
):
    """LAM-1784: an OTel-based litellm callback (e.g. `langfuse_otel`) resolves
    its parent span via `trace.get_current_span()`. The wrapper must make the
    `litellm.completion` span the active OTel span during the underlying call so
    such callbacks attach to it — not to whatever ambient span (a user's
    `@observe` root) happens to be current, which would mis-mark that span as an
    LLM call and suppress litellm's own request span.
    """
    import threading

    from litellm.integrations.custom_logger import CustomLogger
    from opentelemetry import trace

    captured: dict[str, object] = {}
    called = threading.Event()

    class _SpanCapturingCallback(CustomLogger):
        @override
        def log_success_event(
            self,
            kwargs: dict[str, Any],
            response_obj: Any,
            start_time: int,
            end_time: int,
        ):
            # litellm dispatches success callbacks on a background thread, so
            # the main thread must wait for this to run before asserting.
            captured["span_id"] = trace.get_current_span().get_span_context().span_id
            called.set()

    litellm.callbacks = [_SpanCapturingCallback()]
    try:
        _res = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "say hi"}],
            mock_response="Hello there!",
        )
        assert called.wait(timeout=5), "litellm callback did not fire in time"
    finally:
        litellm.callbacks = []

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    # The callback observed our span as the active OTel span.
    assert captured["span_id"] == _ctx(spans[0]).span_id


@pytest.mark.vcr(record_mode="once")
@pytest.mark.asyncio
async def test_litellm_completion_callback_doesnt_create_double_spans(
    span_exporter: InMemorySpanExporter, litellm_callback: LaminarLiteLLMCallback
):
    litellm.callbacks = [litellm_callback]
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"

    _res = await litellm.acompletion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
    )

    # litellm callback is slow, so we need to sleep for a bit for this test to
    # properly catch errors and not dump a lot of errors to the console
    await asyncio.sleep(0.2)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_streaming(span_exporter: InMemorySpanExporter):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = litellm.completion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        stream=True,
    )
    response_id = None
    for chunk in cast(litellm.CustomStreamWrapper, response):
        # consume the stream
        chunk = cast(litellm.ModelResponseStream, chunk)
        if chunk.id:
            response_id = chunk.id

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response_id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": "The capital of France is **Paris**.",
            "tool_calls": None,
            "reasoning_content": None,
            "finish_reason": "stop",
            "index": 0,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the capital of France?",
        }
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


def test_litellm_completion_streaming_records_usage_only_chunk(
    span_exporter: InMemorySpanExporter,
):
    """Usage from the final empty-choice stream chunk must reach the span."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    chunks: list[dict[str, Any]] = [
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [],
            "usage": {
                "prompt_tokens": 5000,
                "completion_tokens": 100,
                "total_tokens": 5100,
                "prompt_tokens_details": {"cached_tokens": 4000},
            },
        },
    ]

    assert list(process_completion_streaming_response(span, iter(chunks))) == chunks

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = spans[0].attributes or {}
    assert attributes["gen_ai.usage.input_tokens"] == 5000
    assert attributes["gen_ai.usage.output_tokens"] == 100
    assert attributes["llm.usage.total_tokens"] == 5100
    assert attributes["gen_ai.usage.cache_read.input_tokens"] == 4000


def test_litellm_completion_streaming_preserves_reasoning_deltas(
    span_exporter: InMemorySpanExporter,
):
    """Reasoning deltas must be accumulated into the output message."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    chunks: list[dict[str, Any]] = [
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning_content": "I should inspect ",
                    },
                }
            ],
        },
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "reasoning_content": "the repository.",
                        "content": "I'll inspect it.",
                    },
                    "finish_reason": "stop",
                }
            ],
        },
    ]

    assert list(process_completion_streaming_response(span, iter(chunks))) == chunks

    output = json.loads(
        cast(
            str, (span_exporter.get_finished_spans()[0].attributes or {})["gen_ai.output.messages"]
        )
    )
    assert output[0]["reasoning_content"] == "I should inspect the repository."
    assert output[0]["content"] == "I'll inspect it."


def test_litellm_completion_streaming_omits_unknown_cache_usage(
    span_exporter: InMemorySpanExporter,
):
    """Missing cache details must not be reported as confirmed zero usage."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    chunks: list[dict[str, str | list[dict[str, str]] | dict[str, int]]] = [
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [],
            "usage": {
                "prompt_tokens": 5000,
                "completion_tokens": 100,
                "total_tokens": 5100,
            },
        }
    ]

    # consume the stream
    _ = list(process_completion_streaming_response(span, iter(chunks)))

    attributes = span_exporter.get_finished_spans()[0].attributes or {}
    assert "gen_ai.usage.cache_read_input_tokens" not in attributes
    assert "gen_ai.usage.cache_read.input_tokens" not in attributes
    assert "gen_ai.usage.cache_creation_input_tokens" not in attributes
    assert "gen_ai.usage.cache_write.input_tokens" not in attributes
    assert "gen_ai.usage.reasoning.output_tokens" not in attributes


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("details", "expected"),
    [
        ({"reasoning_tokens": 123}, 123),
        ({"reasoning_tokens": 0}, 0),
        ({"reasoning_tokens": None}, None),
        ({"reasoning_tokens": True}, None),
        ({"reasoning_tokens": "123"}, None),
        ({}, None),
        (None, None),
        ("not-a-mapping", None),
        (["reasoning_tokens"], None),
    ],
)
def test_litellm_completion_records_reasoning_tokens(
    span_exporter: InMemorySpanExporter, stream: bool, details: Any, expected: int | None
):
    """`completion_tokens_details.reasoning_tokens` lands on the semconv key; junk is skipped."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "total_tokens": 1500,
        "prompt_tokens_details": {"cached_tokens": 200},
        "completion_tokens_details": details,
    }
    response: dict[str, Any] = {
        "id": "chatcmpl-test",
        "model": "o4-mini",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }
    if stream:
        chunks: list[dict[str, Any]] = [
            {
                "id": "chatcmpl-test",
                "model": "o4-mini",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}],
            },
            {"id": "chatcmpl-test", "model": "o4-mini", "choices": [], "usage": usage},
        ]
        assert list(process_completion_streaming_response(span, iter(chunks))) == chunks
    else:
        with Laminar.use_span(span, end_on_exit=True):
            _ = process_completion_response(span, response)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = spans[0].attributes or {}
    if expected is None:
        assert "gen_ai.usage.reasoning.output_tokens" not in attributes
    else:
        assert attributes["gen_ai.usage.reasoning.output_tokens"] == expected
    assert "gen_ai.usage.reasoning_tokens" not in attributes
    # Reasoning is a breakdown of the output, never added to it, and a bad
    # details object must not skip the usage attributes around it.
    assert attributes["gen_ai.usage.input_tokens"] == 1000
    assert attributes["gen_ai.usage.output_tokens"] == 500
    assert attributes["llm.usage.total_tokens"] == 1500
    assert attributes["gen_ai.usage.cache_read.input_tokens"] == 200


def test_litellm_completion_records_reasoning_tokens_from_model_response(
    span_exporter: InMemorySpanExporter,
):
    """litellm's own pydantic `ModelResponse` / `Usage` objects are read too."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    response = litellm.ModelResponse(
        id="chatcmpl-test",
        model="o4-mini",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "Hi"}}],
        usage=litellm.Usage(
            prompt_tokens=10,
            completion_tokens=50,
            total_tokens=60,
            completion_tokens_details={"reasoning_tokens": 42},
        ),
    )
    with Laminar.use_span(span, end_on_exit=True):
        _ = process_completion_response(span, response)

    attributes = span_exporter.get_finished_spans()[0].attributes or {}
    assert attributes["gen_ai.usage.reasoning.output_tokens"] == 42
    assert attributes["gen_ai.usage.output_tokens"] == 50


@pytest.mark.asyncio
async def test_litellm_completion_async_streaming_records_usage_only_chunk(
    span_exporter: InMemorySpanExporter,
):
    """The async stream wrapper must preserve a final usage-only chunk."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    chunks: list[dict[str, Any]] = [
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [{"index": 0, "delta": {"content": "Hello"}}],
        },
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [],
            "usage": {
                "prompt_tokens": 5000,
                "completion_tokens": 100,
                "total_tokens": 5100,
                "prompt_tokens_details": {"cached_tokens": 4000},
            },
        },
    ]

    async def stream():
        for chunk in chunks:
            yield chunk

    received = [
        chunk async for chunk in process_completion_async_streaming_response(span, stream())
    ]
    assert received == chunks

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attributes = spans[0].attributes or {}
    assert attributes["gen_ai.usage.input_tokens"] == 5000
    assert attributes["gen_ai.usage.output_tokens"] == 100
    assert attributes["llm.usage.total_tokens"] == 5100
    assert attributes["gen_ai.usage.cache_read.input_tokens"] == 4000


def test_litellm_completion_streaming_closed_early_ends_span(
    span_exporter: InMemorySpanExporter,
):
    """A consumer that stops reading mid-stream must not leak the span."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    chunks: list[dict[str, Any]] = [
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [{"index": 0, "delta": {"content": "Hel"}}],
        },
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [{"index": 0, "delta": {"content": "lo"}}],
        },
    ]

    gen = process_completion_streaming_response(span, iter(chunks))
    assert next(gen) == chunks[0]
    gen.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes is not None
    assert "Hel" in cast(str, spans[0].attributes["gen_ai.output.messages"])


@pytest.mark.asyncio
async def test_litellm_completion_async_streaming_closed_early_ends_span(
    span_exporter: InMemorySpanExporter,
):
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    chunks: list[dict[str, Any]] = [
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [{"index": 0, "delta": {"content": "Hel"}}],
        },
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [{"index": 0, "delta": {"content": "lo"}}],
        },
    ]

    async def stream():
        for chunk in chunks:
            yield chunk

    gen = process_completion_async_streaming_response(span, stream())
    assert await gen.__anext__() == chunks[0]
    await gen.aclose()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes is not None
    assert "Hel" in cast(str, spans[0].attributes["gen_ai.output.messages"])


@pytest.mark.asyncio
async def test_litellm_completion_async_streaming_preserves_reasoning_deltas(
    span_exporter: InMemorySpanExporter,
):
    """The async stream wrapper must accumulate reasoning deltas."""
    span = Laminar.start_span("litellm.completion", span_type="LLM")
    chunks = [
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": "Think ", "content": ""},
                }
            ],
        },
        {
            "id": "chatcmpl-test",
            "model": "kimi-k3",
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": "carefully.", "content": "Done"},
                    "finish_reason": "stop",
                }
            ],
        },
    ]

    async def stream():
        for chunk in chunks:
            yield chunk

    received = [
        chunk async for chunk in process_completion_async_streaming_response(span, stream())
    ]
    assert received == chunks
    output = json.loads(
        cast(
            str, (span_exporter.get_finished_spans()[0].attributes or {})["gen_ai.output.messages"]
        )
    )
    assert output[0]["reasoning_content"] == "Think carefully."
    assert output[0]["content"] == "Done"


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_streaming_openai(span_exporter: InMemorySpanExporter):
    # LiteLLM calls OpenAI through OpenAI SDK, and other providers via raw HTTP,
    # so for streaming, we return an async generator from OpenAI SDK; thus, separate test.
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"
    response = litellm.completion(
        model="gpt-4.1-nano",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        stream=True,
    )
    response_id = None
    for chunk in cast(litellm.CustomStreamWrapper, response):
        chunk = cast(litellm.ModelResponseStream, chunk)
        if chunk.id:
            response_id = chunk.id

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response_id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": "The capital of France is Paris.",
            "tool_calls": None,
            "finish_reason": "stop",
            "reasoning_content": None,
            "index": 0,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the capital of France?",
        }
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_with_structured_output(span_exporter: InMemorySpanExporter):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = litellm.completion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[
            {
                "role": "user",
                "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
            }
        ],
        response_format=schema,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == cast(
        litellm.ModelResponse, response
    ).id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 17
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 32
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 49
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": '{\n  "name": "Science fair",\n  "people": ["Alice", "Bob"],\n  "dayOfWeek": "Friday"\n}',
            "tool_calls": None,
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
        }
    ]
    assert (
        json.loads(
            cast(str, (spans[0].attributes or {})["gen_ai.request.structured_output_schema"])
        )
        == schema
    )
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_with_structured_output_pydantic(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = litellm.completion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[
            {
                "role": "user",
                "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
            }
        ],
        response_format=Event,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == cast(
        litellm.ModelResponse, response
    ).id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 17
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 32
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 49
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": '{\n  "name": "Science fair",\n  "people": ["Alice", "Bob"],\n  "dayOfWeek": "Friday"\n}',
            "tool_calls": None,
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
        }
    ]
    assert (
        json.loads(
            cast(str, (spans[0].attributes or {})["gen_ai.request.structured_output_schema"])
        )
        == Event.model_json_schema()
    )
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_with_tool_call(span_exporter: InMemorySpanExporter):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = cast(
        litellm.ModelResponse,
        litellm.completion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo?",
                }
            ],
            tools=[tools[0]],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response.id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 65
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 15
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 80
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": response.choices[0].message.tool_calls[0].id,
                    "index": 0,
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo"}',
                    },
                }
            ],
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo?",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.tool.definitions"])) == [
        tools[0]
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_with_parallel_tool_calls(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = cast(
        litellm.ModelResponse,
        litellm.completion(
            model="gemini/gemini-2.5-flash",
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo? What are the latest news there?",
                }
            ],
            tools=tools,
            thinking={
                "type": "enabled",
                "budget_tokens": 0,
            },
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash"
    assert (spans[0].attributes or {})["gen_ai.request.thinking_type"] == "enabled"
    assert (spans[0].attributes or {})["gen_ai.request.thinking_budget"] == 0
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response.id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 129
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 34
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 163
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": response.choices[0].message.tool_calls[0].id,
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo, Japan"}',
                    },
                    "index": 0,
                    "type": "function",
                },
                {
                    "id": response.choices[0].message.tool_calls[1].id,
                    "function": {
                        "name": "get_news",
                        "arguments": '{"location": "Tokyo, Japan"}',
                    },
                    "index": 1,
                    "type": "function",
                },
            ],
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo? What are the latest news there?",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.tool.definitions"])) == tools
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    assert (spans[0].attributes or {})["lmnr.span.instrumentation_source"] == "python"
    assert (spans[0].attributes or {})["lmnr.span.sdk_version"] == __version__


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_with_tool_call_history(span_exporter: InMemorySpanExporter):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"

    response1 = cast(
        litellm.ModelResponse,
        litellm.completion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo?",
                }
            ],
            tools=[tools[0]],
        ),
    )
    assert response1.choices[0].message.tool_calls is not None
    response2 = cast(
        litellm.ModelResponse,
        litellm.completion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo?",
                },
                response1.choices[0].message,
                {
                    "role": "tool",
                    "content": "Sunny, 22°C.",
                    "tool_call_id": response1.choices[0].message.tool_calls[0].id,
                },
            ],
            tools=[tools[0]],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span1 = min(spans, key=lambda x: x.start_time or 0)
    span2 = sorted(spans, key=lambda x: x.start_time or 0)[1]

    for span in spans:
        assert span.name == "litellm.completion"
        assert (span.attributes or {})["gen_ai.system"] == "gemini"
        assert (span.attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
        assert (span.attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
        assert json.loads(cast(str, (span.attributes or {})["gen_ai.tool.definitions"])) == [
            tools[0]
        ]
        assert (span.attributes or {})["lmnr.span.path"] == ("litellm.completion",)
        assert (span.attributes or {})["lmnr.span.ids_path"] == (
            str(uuid.UUID(int=_ctx(span).span_id)),
        )
        check_span_has_basic_attributes(span)

    assert (span1.attributes or {})["gen_ai.response.id"] == response1.id
    assert (span2.attributes or {})["gen_ai.response.id"] == response2.id

    assert (span1.attributes or {})["gen_ai.usage.input_tokens"] == 65
    assert (span1.attributes or {})["gen_ai.usage.output_tokens"] == 15
    assert (span1.attributes or {})["llm.usage.total_tokens"] == 80

    assert (span2.attributes or {})["gen_ai.usage.input_tokens"] == 101
    assert (span2.attributes or {})["gen_ai.usage.output_tokens"] == 13
    assert (span2.attributes or {})["llm.usage.total_tokens"] == 114

    assert json.loads(cast(str, (span1.attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": response1.choices[0].message.tool_calls[0]["id"],
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo"}',
                    },
                    "index": 0,
                    "type": "function",
                }
            ],
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (span1.attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo?",
        }
    ]

    assert json.loads(cast(str, (span2.attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": "The weather in Tokyo is sunny and 22°C.",
            "tool_calls": None,
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (span2.attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo?",
        },
        response1.choices[0].message.model_dump(mode="json"),
        {
            "role": "tool",
            "content": "Sunny, 22°C.",
            "tool_call_id": response1.choices[0].message.tool_calls[0]["id"],
        },
    ]


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_streaming_with_tool_call(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = litellm.completion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[
            {
                "role": "user",
                "content": "What is the weather in Tokyo?",
            }
        ],
        stream=True,
        tools=[tools[0]],
    )

    response_id = None
    tool_call_id = None
    for chunk in cast(litellm.CustomStreamWrapper, response):
        chunk = cast(litellm.ModelResponseStream, chunk)
        if chunk.id:
            response_id = chunk.id
        if chunk.choices[0].delta.tool_calls:
            tool_call_id = chunk.choices[0].delta.tool_calls[0].id

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response_id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "finish_reason": "tool_calls",
            "reasoning_content": None,
            "index": 0,
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo"}',
                    },
                    "index": 0,
                    "type": "function",
                }
            ],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo?",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.tool.definitions"])) == [
        tools[0]
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_streaming_with_tool_call_openai(
    span_exporter: InMemorySpanExporter,
):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"
    response = litellm.completion(
        model="gpt-4.1-nano",
        messages=[
            {
                "role": "user",
                "content": "What is the weather in Tokyo?",
            }
        ],
        stream=True,
        tools=[tools[0]],
    )

    response_id = None
    tool_call_id = None
    for chunk in cast(litellm.CustomStreamWrapper, response):
        chunk = cast(litellm.ModelResponseStream, chunk)
        if chunk.id:
            response_id = chunk.id
        if chunk.choices[0].delta.tool_calls:
            for tc in chunk.choices[0].delta.tool_calls:
                if tc.id:
                    tool_call_id = tc.id

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response_id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "finish_reason": "tool_calls",
            "index": 0,
            "reasoning_content": None,
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo"}',
                    },
                    "index": 0,
                    "type": "function",
                }
            ],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo?",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.tool.definitions"])) == [
        tools[0]
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_basic_async(span_exporter: InMemorySpanExporter):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = cast(
        litellm.ModelResponse,
        await litellm.acompletion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response.id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 8
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 8
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 16
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": "The capital of France is **Paris**.",
            "tool_calls": None,
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the capital of France?",
        }
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_streaming_async(span_exporter: InMemorySpanExporter):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = cast(
        litellm.CustomStreamWrapper,
        await litellm.acompletion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            stream=True,
        ),
    )
    response_id = None
    async for chunk in response:
        if chunk.id:
            response_id = chunk.id

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response_id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": "The capital of France is **Paris**.",
            "tool_calls": None,
            "reasoning_content": None,
            "finish_reason": "stop",
            "index": 0,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the capital of France?",
        }
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_streaming_async_openai(
    span_exporter: InMemorySpanExporter,
):
    # LiteLLM calls OpenAI through OpenAI SDK, and other providers via raw HTTP,
    # so for streaming, we return an async generator from OpenAI SDK; thus, separate test.
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"
    response = cast(
        litellm.CustomStreamWrapper,
        await litellm.acompletion(
            model="gpt-4.1-nano",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            stream=True,
        ),
    )
    response_id = None
    async for chunk in response:
        if chunk.id:
            response_id = chunk.id

    spans = span_exporter.get_finished_spans()
    print([span.name for span in spans])
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response_id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": "The capital of France is Paris.",
            "tool_calls": None,
            "reasoning_content": None,
            "finish_reason": "stop",
            "index": 0,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the capital of France?",
        }
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_with_structured_output_async(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = await litellm.acompletion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[
            {
                "role": "user",
                "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
            }
        ],
        response_format=schema,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == cast(
        litellm.ModelResponse, response
    ).id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 17
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 29
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 46
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": '{\n"name": "Science fair",\n"people": ["Alice", "Bob"],\n"dayOfWeek": "Friday"\n}',
            "tool_calls": None,
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
        }
    ]
    assert (
        json.loads(
            cast(str, (spans[0].attributes or {})["gen_ai.request.structured_output_schema"])
        )
        == schema
    )
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_with_structured_output_pydantic_async(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = await litellm.acompletion(
        model="gemini/gemini-2.5-flash-lite",
        messages=[
            {
                "role": "user",
                "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
            }
        ],
        response_format=Event,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == cast(
        litellm.ModelResponse, response
    ).id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 17
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 32
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 49
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": '{\n  "name": "Science fair",\n  "people": ["Alice", "Bob"],\n  "dayOfWeek": "Friday"\n}',
            "tool_calls": None,
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "Alice and Bob go to a Science fair on Friday. Extract the event information.",
        }
    ]
    assert (
        json.loads(
            cast(str, (spans[0].attributes or {})["gen_ai.request.structured_output_schema"])
        )
        == Event.model_json_schema()
    )
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_with_tool_call_async(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = cast(
        litellm.ModelResponse,
        await litellm.acompletion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo?",
                }
            ],
            tools=[tools[0]],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response.id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 65
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 15
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 80
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": response.choices[0].message.tool_calls[0].id,
                    "index": 0,
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo"}',
                    },
                }
            ],
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo?",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.tool.definitions"])) == [
        tools[0]
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_with_parallel_tool_calls_async(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = cast(
        litellm.ModelResponse,
        await litellm.acompletion(
            model="gemini/gemini-2.5-flash",
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo? What are the latest news there?",
                }
            ],
            tools=tools,
            thinking={
                "type": "enabled",
                "budget_tokens": 0,
            },
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash"
    assert (spans[0].attributes or {})["gen_ai.request.thinking_type"] == "enabled"
    assert (spans[0].attributes or {})["gen_ai.request.thinking_budget"] == 0
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response.id
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 129
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 34
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 163
    assert response.choices[0].message.tool_calls is not None
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": response.choices[0].message.tool_calls[0].id,
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo, Japan"}',
                    },
                    "index": 0,
                    "type": "function",
                },
                {
                    "id": response.choices[0].message.tool_calls[1].id,
                    "function": {
                        "name": "get_news",
                        "arguments": '{"location": "Tokyo, Japan"}',
                    },
                    "index": 1,
                    "type": "function",
                },
            ],
            "function_call": None,
            "images": [],
            "thinking_blocks": [],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo? What are the latest news there?",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.tool.definitions"])) == tools
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_streaming_with_tool_call_async(
    span_exporter: InMemorySpanExporter,
):
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"
    response = cast(
        litellm.CustomStreamWrapper,
        await litellm.acompletion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo?",
                }
            ],
            stream=True,
            tools=[tools[0]],
        ),
    )

    response_id = None
    tool_call_id = None
    async for chunk in response:
        if chunk.id:
            response_id = chunk.id
        if chunk.choices[0].delta.tool_calls:
            tool_call_id = chunk.choices[0].delta.tool_calls[0].id

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.completion"
    assert (spans[0].attributes or {})["gen_ai.system"] == "gemini"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gemini/gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.model"] == "gemini-2.5-flash-lite"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response_id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "content": None,
            "finish_reason": "tool_calls",
            "index": 0,
            "reasoning_content": None,
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Tokyo"}',
                    },
                    "index": 0,
                    "type": "function",
                }
            ],
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {
            "role": "user",
            "content": "What is the weather in Tokyo?",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.tool.definitions"])) == [
        tools[0]
    ]
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.completion",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_completion_via_responses_bridge_creates_one_span(
    span_exporter: InMemorySpanExporter,
):
    """A model that only speaks the Responses API makes litellm re-enter its own
    public API: `completion()` transforms the request and calls `responses()`.
    Both entry points are instrumented, so without a re-entrancy guard a single
    user-visible call produced two LLM spans carrying identical messages and
    identical usage — doubling the token and cost totals on the trace.
    """
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        litellm.ModelResponse,
        litellm.completion(
            model="openai/responses/gpt-4.1-nano",
            messages=[
                {"content": "Be very crisp in your response.", "role": "system"},
                {"content": "What is the capital of France?", "role": "user"},
            ],
        ),
    )

    spans = span_exporter.get_finished_spans()
    # The surviving span is the entry point the caller actually invoked, and it
    # carries the usage exactly once.
    assert [span.name for span in spans] == ["litellm.completion"]
    attributes = spans[0].attributes or {}
    assert attributes["gen_ai.usage.input_tokens"] == 25
    assert attributes["gen_ai.usage.output_tokens"] == 3
    # Deduplicating must not cost us any detail: the kept span still has the
    # full request and response, transformed back to the completions shape.
    assert attributes["gen_ai.response.model"] == "gpt-4.1-nano"
    assert json.loads(cast(str, attributes["gen_ai.input.messages"])) == [
        {"content": "Be very crisp in your response.", "role": "system"},
        {"content": "What is the capital of France?", "role": "user"},
    ]
    assert json.loads(cast(str, attributes["gen_ai.output.messages"])) == [
        {
            "content": "Paris.",
            "role": "assistant",
            "tool_calls": None,
            "function_call": None,
            "provider_specific_fields": {
                "openai_responses_replay": {
                    "checksum": "535d035257a42f6fbf948766139d5d95fe828bd31bd7ca4ac323bbcfdfd72390",
                    "items": [
                        {
                            "parts": [
                                6,
                            ],
                            "type": "message",
                        },
                    ],
                    "version": 1,
                },
            },
        }
    ]
    assert response.choices[0].message.content == "Paris."
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_completion_via_responses_bridge_creates_one_span_async(
    span_exporter: InMemorySpanExporter,
):
    """Async twin of the above, and the path that actually bit us in production:
    the wrapper returns a coroutine, so the nested `responses()` call runs while
    the wrapper only holds the litellm context flag — our span is no longer the
    active OTel span. The duplicate therefore landed as a *sibling* of the
    caller's parent span rather than as a child of `litellm.completion`.
    """
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        litellm.ModelResponse,
        await litellm.acompletion(
            model="openai/responses/gpt-4.1-nano",
            messages=[
                {"content": "Be very crisp in your response.", "role": "system"},
                {"content": "What is the capital of France?", "role": "user"},
            ],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["litellm.completion"]
    attributes = spans[0].attributes or {}
    assert attributes["gen_ai.usage.input_tokens"] == 25
    assert attributes["gen_ai.usage.output_tokens"] == 3
    assert response.choices[0].message.content
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_responses_via_completion_bridge_creates_one_span(
    span_exporter: InMemorySpanExporter,
):
    """The bridge runs in both directions: a `responses()` call for a provider
    that only speaks chat completions is re-entered through `completion()`. Same
    guard, opposite nesting — here `litellm.responses` is the span that survives.
    """
    if "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = "test-key"

    _ = litellm.responses(
        model="gemini/gemini-2.5-flash-lite",
        input=[{"content": "What is the capital of France?", "role": "user"}],
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["litellm.responses"]
    attributes = spans[0].attributes or {}
    assert attributes["gen_ai.usage.input_tokens"] == 8
    assert attributes["gen_ai.usage.output_tokens"] == 8
    check_span_has_basic_attributes(spans[0])


@pytest.mark.parametrize("stream", [False, True])
def test_litellm_responses_records_cache_write_tokens(
    span_exporter: InMemorySpanExporter, stream: bool
):
    response: dict[str, Any] = {
        "usage": {
            "input_tokens": 100,
            "output_tokens": 10,
            "total_tokens": 110,
            "input_tokens_details": {"cached_tokens": 25, "cache_write_tokens": 40},
        },
    }
    span = Laminar.start_span("litellm.responses", span_type="LLM")
    if stream:
        chunks = [{"type": "response.completed", "response": response}]
        assert list(process_responses_streaming_response(span, iter(chunks))) == chunks
    else:
        with Laminar.use_span(span, end_on_exit=True):
            process_responses_response(span, response)

    (finished_span,) = span_exporter.get_finished_spans()
    attributes = finished_span.attributes or {}
    assert attributes["gen_ai.usage.cache_read.input_tokens"] == 25
    assert attributes["gen_ai.usage.input_tokens"] == 100
    assert attributes["gen_ai.usage.cache_write.input_tokens"] == 40


@pytest.mark.parametrize("event_type", ["response.incomplete", "response.failed"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_litellm_responses_stream_records_non_completed_terminal_event(
    span_exporter: InMemorySpanExporter, event_type: str, is_async: bool
):
    chunks: list[dict[str, Any]] = [
        {"type": "response.created", "response": {"id": "resp_1", "output": []}},
        {
            "type": event_type,
            "response": {
                "id": "resp_1",
                "model": "gpt-4.1-nano",
                "usage": {"input_tokens": 100, "output_tokens": 16, "total_tokens": 116},
                "output": [{"type": "message", "role": "assistant", "content": []}],
            },
        },
    ]
    span = Laminar.start_span("litellm.responses", span_type="LLM")
    if is_async:

        async def stream():
            for chunk in chunks:
                yield chunk

        received = [c async for c in process_responses_async_streaming_response(span, stream())]
    else:
        received = list(process_responses_streaming_response(span, iter(chunks)))
    assert received == chunks

    (finished_span,) = span_exporter.get_finished_spans()
    attributes = finished_span.attributes or {}
    assert attributes["gen_ai.response.id"] == "resp_1"
    assert attributes["gen_ai.usage.input_tokens"] == 100
    assert attributes["gen_ai.usage.output_tokens"] == 16
    assert (
        json.loads(cast(str, attributes["gen_ai.output.messages"]))
        == chunks[-1]["response"]["output"]
    )


@pytest.mark.vcr(record_mode="once")
def test_litellm_responses_basic(span_exporter: InMemorySpanExporter):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        litellm.ResponsesAPIResponse,
        litellm.responses(
            model="gpt-4.1-nano",
            input=[
                {"content": "Be very crisp in your response.", "role": "system"},
                {"content": "What is the capital of France?", "role": "user"},
            ],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.responses"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response.id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "id": cast(litellm.ResponseOutputItem, response.output[0]).id,
            "content": [
                {
                    "annotations": [],
                    "text": "Paris.",
                    "type": "output_text",
                    "logprobs": [],
                }
            ],
            "role": "assistant",
            "status": "completed",
            "type": "message",
            "phase": None,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {"content": "Be very crisp in your response.", "role": "system"},
        {"content": "What is the capital of France?", "role": "user"},
    ]
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 25
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 3
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 28
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.responses",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
@pytest.mark.parametrize("stream", [False, True])
def test_litellm_responses_reasoning_effort(span_exporter: InMemorySpanExporter, stream: bool):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = litellm.responses(
        model="gpt-5-nano",
        input="How many times does the letter 'r' appear in the word strawberry?",
        reasoning={"effort": "low"},
        stream=stream,
    )
    if stream:
        for _ in cast(SyncResponsesAPIStreamingIterator, response):
            pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (spans[0].attributes or {})["gen_ai.request.reasoning.level"] == "low"
    assert (spans[0].attributes or {})["gen_ai.response.reasoning.level"] == "low"
    # Recorded `usage.output_tokens_details.reasoning_tokens`, a subset of output tokens
    assert (spans[0].attributes or {})["gen_ai.usage.reasoning.output_tokens"] == (
        192 if stream else 128
    )
    assert "gen_ai.usage.reasoning_tokens" not in (spans[0].attributes or {})


@pytest.mark.vcr(record_mode="once")
def test_litellm_responses_streaming(span_exporter: InMemorySpanExporter):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        SyncResponsesAPIStreamingIterator,
        litellm.responses(
            model="gpt-4.1-nano",
            input=[
                {"content": "Be very crisp in your response.", "role": "system"},
                {"content": "What is the capital of France?", "role": "user"},
            ],
            stream=True,
        ),
    )
    final_response = None
    for chunk in cast(Iterator[Any], response):
        if chunk.type == "response.completed":
            final_response = chunk.response

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.responses"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert final_response is not None
    assert (spans[0].attributes or {})["gen_ai.response.id"] == final_response.id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "id": final_response.output[0].id,
            "content": [
                {
                    "annotations": [],
                    "text": "Paris",
                    "type": "output_text",
                    "logprobs": [],
                }
            ],
            "role": "assistant",
            "status": "completed",
            "type": "message",
            "phase": None,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {"content": "Be very crisp in your response.", "role": "system"},
        {"content": "What is the capital of France?", "role": "user"},
    ]
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 25
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 2
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 27
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.responses",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.vcr(record_mode="once")
def test_litellm_responses_with_tool_call(span_exporter: InMemorySpanExporter):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        litellm.ResponsesAPIResponse,
        litellm.responses(
            model="gpt-4.1-nano",
            input=[
                {"content": "Be very crisp in your response.", "role": "system"},
                {"content": "What is the weather in Tokyo?", "role": "user"},
            ],
            tools=[cast(Any, responses_tools[0])],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.responses"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == response.id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "arguments": '{"location":"Tokyo"}',
            "call_id": cast(Any, response.output[0]).call_id,
            "name": "get_weather",
            "namespace": None,
            "caller": None,
            "async_": None,
            "type": "function_call",
            "id": cast(litellm.ResponseOutputItem, response.output[0]).id,
            "status": "completed",
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {"content": "Be very crisp in your response.", "role": "system"},
        {"content": "What is the weather in Tokyo?", "role": "user"},
    ]
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 77
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 31
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 108
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.responses",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_responses_basic_async(span_exporter: InMemorySpanExporter):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        litellm.ResponsesAPIResponse,
        await litellm.aresponses(
            model="gpt-4.1-nano",
            input=[
                {"content": "Be very crisp in your response.", "role": "system"},
                {"content": "What is the capital of France?", "role": "user"},
            ],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.responses"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == extract_original_response_id(
        response.id
    )
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "id": cast(litellm.ResponseOutputItem, response.output[0]).id,
            "content": [
                {
                    "annotations": [],
                    "text": "Paris",
                    "type": "output_text",
                    "logprobs": [],
                }
            ],
            "role": "assistant",
            "status": "completed",
            "type": "message",
            "phase": None,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {"content": "Be very crisp in your response.", "role": "system"},
        {"content": "What is the capital of France?", "role": "user"},
    ]
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 25
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 2
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 27
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.responses",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_responses_streaming_async(span_exporter: InMemorySpanExporter):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        AsyncIterator[Any],
        cast(
            object,
            await litellm.aresponses(
                model="gpt-4.1-nano",
                input=[
                    {"content": "Be very crisp in your response.", "role": "system"},
                    {"content": "What is the capital of France?", "role": "user"},
                ],
                stream=True,
            ),
        ),
    )
    final_response = None
    async for chunk in response:
        if chunk.type == "response.completed":
            final_response = chunk.response

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.responses"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    # In streaming, we only have a chance to get the response ID after the LiteLLM magic,
    # so we check for the exact match. This is not too critical, users may extract the response ID manually,
    # if needed for debugging purposes.
    assert final_response is not None
    assert (spans[0].attributes or {})["gen_ai.response.id"] == final_response.id
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "id": final_response.output[0].id,
            "content": [
                {
                    "annotations": [],
                    "text": "Paris",
                    "type": "output_text",
                    "logprobs": [],
                }
            ],
            "role": "assistant",
            "status": "completed",
            "type": "message",
            "phase": None,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {"content": "Be very crisp in your response.", "role": "system"},
        {"content": "What is the capital of France?", "role": "user"},
    ]
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 25
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 2
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 27
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.responses",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])


@pytest.mark.asyncio
@pytest.mark.vcr(record_mode="once")
async def test_litellm_responses_with_tool_call_async(
    span_exporter: InMemorySpanExporter,
):
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = "test-key"

    response = cast(
        litellm.ResponsesAPIResponse,
        await litellm.aresponses(
            model="gpt-4.1-nano",
            input=[
                {"content": "Be very crisp in your response.", "role": "system"},
                {"content": "What is the weather in Tokyo?", "role": "user"},
            ],
            tools=[cast(Any, responses_tools[0])],
        ),
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "litellm.responses"
    assert (spans[0].attributes or {})["gen_ai.system"] == "openai"
    assert (spans[0].attributes or {})["gen_ai.request.model"] == "gpt-4.1-nano"
    assert (spans[0].attributes or {})["gen_ai.response.id"] == extract_original_response_id(
        response.id
    )
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.output.messages"])) == [
        {
            "arguments": '{"location":"Tokyo"}',
            "call_id": cast(Any, response.output[0]).call_id,
            "name": "get_weather",
            "type": "function_call",
            "caller": None,
            "id": cast(litellm.ResponseOutputItem, response.output[0]).id,
            "status": "completed",
            "namespace": None,
            "async_": None,
        }
    ]
    assert json.loads(cast(str, (spans[0].attributes or {})["gen_ai.input.messages"])) == [
        {"content": "Be very crisp in your response.", "role": "system"},
        {"content": "What is the weather in Tokyo?", "role": "user"},
    ]
    assert (spans[0].attributes or {})["gen_ai.usage.input_tokens"] == 77
    assert (spans[0].attributes or {})["gen_ai.usage.output_tokens"] == 31
    assert (spans[0].attributes or {})["llm.usage.total_tokens"] == 108
    assert (spans[0].attributes or {})["lmnr.span.path"] == ("litellm.responses",)
    assert (spans[0].attributes or {})["lmnr.span.ids_path"] == (
        str(uuid.UUID(int=_ctx(spans[0]).span_id)),
    )
    check_span_has_basic_attributes(spans[0])
