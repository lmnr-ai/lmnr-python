"""openinference -> Laminar translation, on what the instrumentors really
recorded (`fixtures/python_payloads.json`). No tracer provider involved."""

from __future__ import annotations

import json
from typing import Any

import pytest
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_REQUEST_MAX_TOKENS,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_REQUEST_TEMPERATURE,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_SYSTEM,
    GEN_AI_TOOL_DEFINITIONS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
)

from lmnr.opentelemetry_lib.bridges.openinference.translate import (
    Translated,
    translate_attributes,
)
from lmnr.opentelemetry_lib.bridges.shared.attributes import (
    GEN_AI_USAGE_COST,
    LLM_USAGE_TOTAL_TOKENS,
)
from lmnr.opentelemetry_lib.tracing.attributes import (
    ASSOCIATION_PROPERTIES,
    SPAN_INPUT,
    SPAN_OUTPUT,
    SPAN_TYPE,
)

from .conftest import load_payloads

PAYLOADS = load_payloads()


def _copy(attrs: dict[str, Any]) -> dict[str, Any]:
    """Laminar's copy of a span: its attributes with the translation applied."""
    translated: Translated = translate_attributes(attrs)
    out = dict(attrs)
    for key, value in translated.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = value
    return out


def _spans(scenario: str) -> list[dict[str, Any]]:
    return [_copy(s["attributes"]) for s in PAYLOADS[scenario]]


@pytest.mark.parametrize("scenario", ["openai_chat", "openai_responses", "anthropic"])
def test_tool_loop_output_is_in_the_next_calls_history(scenario: str):
    first, second = _spans(scenario)
    output = json.loads(first[GEN_AI_OUTPUT_MESSAGES])
    history = json.loads(second[GEN_AI_INPUT_MESSAGES])
    # The tool-call turn call 1 produced is byte-identical in call 2's input,
    # which is what app-server's message dedup needs.
    assert output[0] in history
    tool_call = output[0]["content"][-1]
    assert tool_call["type"] == "tool_call"
    assert tool_call["name"] == "get_weather"
    assert json.loads(tool_call["arguments"]) == {"city": "Paris"}
    assert history[-1] == {
        "role": "tool",
        "content": "Sunny, 20C",
        "tool_call_id": tool_call["id"],
    }
    assert history[0] == {"role": "system", "content": "Be brief."}


@pytest.mark.parametrize("scenario", ["openai_chat", "openai_responses", "anthropic"])
def test_llm_span_becomes_a_laminar_llm_span(scenario: str):
    span = _spans(scenario)[1]
    assert span[SPAN_TYPE] == "LLM"
    assert span[GEN_AI_SYSTEM] == ("anthropic" if scenario == "anthropic" else "openai")
    assert span[GEN_AI_REQUEST_MODEL]
    assert span[GEN_AI_RESPONSE_MODEL].startswith(
        "claude-haiku-4-5" if scenario == "anthropic" else "gpt-5.4-nano"
    )
    assert span[GEN_AI_USAGE_INPUT_TOKENS] > 0
    assert span[GEN_AI_USAGE_OUTPUT_TOKENS] > 0
    assert (
        span[LLM_USAGE_TOTAL_TOKENS]
        == span[GEN_AI_USAGE_INPUT_TOKENS] + span[GEN_AI_USAGE_OUTPUT_TOKENS]
    )
    tools = json.loads(span[GEN_AI_TOOL_DEFINITIONS])
    assert len(tools) == 1
    assert json.loads(span[GEN_AI_OUTPUT_MESSAGES])[0]["role"] == "assistant"
    # Converted payloads are not stored twice.
    for key in span:
        assert not key.startswith(("llm.input_messages.", "llm.output_messages.", "llm.tools."))
    for key in (
        "llm.token_count.prompt",
        "llm.token_count.completion",
        "llm.token_count.total",
        "llm.token_count.prompt_details.cache_read",
        "llm.token_count.completion_details.reasoning",
        "input.value",
        "output.value",
        "input.mime_type",
        "llm.model_name",
    ):
        assert key not in span
    assert SPAN_INPUT not in span and SPAN_OUTPUT not in span
    # Unconverted values stay.
    assert "llm.finish_reason" in span


def test_anthropic_request_model_and_parameters():
    span = _spans("anthropic")[0]
    assert span[GEN_AI_REQUEST_MODEL] == "claude-haiku-4-5"
    assert span[GEN_AI_RESPONSE_MODEL] == "claude-haiku-4-5-20251001"
    assert span[GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert "llm.invocation_parameters" not in span


def test_openai_details_and_session_attributes():
    span = _spans("openai_chat")[0]
    assert span[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 0
    assert span[GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 0
    # Only `model` is left, which has no request attribute.
    assert json.loads(span["llm.invocation_parameters"]) == {"model": "gpt-5.4-nano"}
    assert span[f"{ASSOCIATION_PROPERTIES}.session_id"] == "sess-1"
    assert span[f"{ASSOCIATION_PROPERTIES}.user_id"] == "user-1"
    assert span[f"{ASSOCIATION_PROPERTIES}.metadata.env"] == "test"
    assert span[f"{ASSOCIATION_PROPERTIES}.tags"] == ["a", "b"]
    # The source attributes stay as they were.
    assert span["session.id"] == "sess-1"


def test_streamed_chat():
    (span,) = _spans("openai_chat_stream")
    assert json.loads(span[GEN_AI_OUTPUT_MESSAGES]) == [
        {"role": "assistant", "content": "Hi! 👋 How can I help you today?"}
    ]
    assert span["gen_ai.request.model"] == "gpt-5.4-nano-2026-03-17"


def test_manual_spans():
    spans = {s["name"]: _copy(s["attributes"]) for s in PAYLOADS["manual"]}
    chain = spans["pipeline"]
    assert chain[SPAN_TYPE] == "DEFAULT"
    # text/plain is encoded as a JSON string; app-server parses the payload.
    assert json.loads(chain[SPAN_INPUT]) == "hi"
    assert json.loads(chain[SPAN_OUTPUT]) == "HI"
    assert "input.value" not in chain and "input.mime_type" not in chain

    tool = spans["lookup"]
    assert tool[SPAN_TYPE] == "TOOL"
    assert json.loads(tool[SPAN_INPUT]) == {"city": "Paris"}
    assert tool["tool.name"] == "lookup"

    agent = spans["agent-run"]
    assert agent[SPAN_TYPE] == "DEFAULT"
    assert json.loads(agent[SPAN_OUTPUT]) == {"done": True}
    assert spans["plain"] == {}


def test_text_payload_that_looks_like_json_stays_text():
    span = _copy(
        {"openinference.span.kind": "CHAIN", "input.value": "42", "input.mime_type": "text/plain"}
    )
    assert json.loads(span[SPAN_INPUT]) == "42"


def test_completions_api_prompts_and_choices():
    span = _copy(
        {
            "openinference.span.kind": "LLM",
            "llm.model_name": "gpt-3.5-turbo-instruct",
            "llm.prompts.0.prompt.text": "Say hi",
            "llm.choices.0.completion.text": "hi",
            "llm.invocation_parameters": '{"temperature": 0.5}',
            "llm.cost.total": 0.002,
        }
    )
    assert json.loads(span[GEN_AI_INPUT_MESSAGES]) == [{"role": "user", "content": "Say hi"}]
    assert json.loads(span[GEN_AI_OUTPUT_MESSAGES]) == [{"role": "assistant", "content": "hi"}]
    assert span[GEN_AI_REQUEST_TEMPERATURE] == 0.5
    assert "llm.invocation_parameters" not in span
    assert span[GEN_AI_USAGE_COST] == 0.002
    assert not any(k.startswith(("llm.prompts.", "llm.choices.")) for k in span)


@pytest.mark.parametrize(
    ("attrs", "provider"),
    [
        ({"llm.provider": "google", "llm.system": "vertexai"}, "vertex_ai"),
        ({"llm.provider": "google", "llm.system": "google"}, "gemini"),
        ({"llm.provider": "aws"}, "bedrock"),
        ({"llm.system": "mistralai"}, "mistral"),
        ({"llm.provider": "azure", "llm.system": "openai"}, "azure"),
        ({"llm.provider": "Unknown"}, None),
    ],
)
def test_provider_aliases(attrs: dict[str, Any], provider: str | None):
    span = _copy({"openinference.span.kind": "LLM", "llm.model_name": "m", **attrs})
    assert span.get(GEN_AI_SYSTEM) == provider


def test_retriever_documents_become_the_output():
    span = _copy(
        {
            "openinference.span.kind": "RETRIEVER",
            "input.value": "query",
            "retrieval.documents.0.document.id": "d1",
            "retrieval.documents.0.document.content": "text",
            "retrieval.documents.0.document.score": 0.9,
            "retrieval.documents.0.document.metadata": '{"source": "wiki"}',
        }
    )
    assert json.loads(span[SPAN_OUTPUT]) == [
        {"id": "d1", "content": "text", "score": 0.9, "metadata": {"source": "wiki"}}
    ]
    assert not any(k.startswith("retrieval.documents.") for k in span)


def test_embedding_span():
    span = _copy(
        {
            "openinference.span.kind": "EMBEDDING",
            "embedding.model_name": "text-embedding-3-small",
            "llm.provider": "openai",
            "llm.token_count.prompt": 4,
            "embedding.embeddings.0.embedding.text": "hello",
        }
    )
    assert span[SPAN_TYPE] == "LLM"
    assert span[GEN_AI_REQUEST_MODEL] == "text-embedding-3-small"
    assert span[GEN_AI_USAGE_INPUT_TOKENS] == 4
    assert span["embedding.embeddings.0.embedding.text"] == "hello"


def test_agent_span_with_a_model_name_is_not_typed_llm():
    span = _copy({"openinference.span.kind": "AGENT", "llm.model_name": "gpt-4o"})
    assert span[SPAN_TYPE] == "DEFAULT"
    assert span["llm.model_name"] == "gpt-4o"


def test_tools_copied_into_invocation_parameters_are_dropped():
    span = _copy(
        {
            "openinference.span.kind": "LLM",
            "llm.invocation_parameters": '{"model": "m", "tools": [{"name": "t"}], "max_tokens": 5}',
            "llm.tools.0.tool.json_schema": '{"name": "t"}',
        }
    )
    assert json.loads(span["llm.invocation_parameters"]) == {"model": "m"}
    assert json.loads(span[GEN_AI_TOOL_DEFINITIONS]) == [{"name": "t"}]


def test_unreadable_attributes_translate_to_nothing():
    assert translate_attributes(
        {"openinference.span.kind": "LLM", "llm.invocation_parameters": "{"}
    ) == {SPAN_TYPE: "LLM"}
