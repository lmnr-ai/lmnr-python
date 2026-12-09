"""Recorded Braintrust rows, replayed through the bridge's recorder.

`fixtures/python_sdk_rows.json` holds the rows braintrust 0.54.0 uploaded to
`/logs3` for each integration (`fixtures/record.py` re-records it; see
`bridges/braintrust/AGENTS.md`). `fixtures/js_sdk_rows.json` holds the rows
the JS SDK (braintrust 4.0.0) uploaded for the same scenarios, a copy of the
TS SDK's `test/braintrust-bridge/fixtures/js-sdk-rows.json`: the row format is
shared, so both recorders read both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan

from lmnr.opentelemetry_lib.bridges.braintrust.spans import (
    BraintrustSpanRecorder,
    span_id_of,
    trace_id_of,
)
from lmnr.opentelemetry_lib.bridges.braintrust.translate import (
    error_status_message,
    exception_attributes,
)
from lmnr.opentelemetry_lib.bridges.shared.ids import fnv1a_64
from lmnr.opentelemetry_lib.tracing.attributes import (
    ASSOCIATION_PROPERTIES,
    SPAN_BRIDGE_NAME,
    SPAN_INPUT,
    SPAN_OUTPUT,
    SPAN_PATH,
    SPAN_TYPE,
)

from .conftest import Laminar, attrs, ids, parent_id

FIXTURES: dict[str, list[dict[str, Any]]] = json.loads(
    (Path(__file__).parent / "fixtures" / "python_sdk_rows.json").read_text()
)
JS_FIXTURES: dict[str, list[dict[str, Any]]] = json.loads(
    (Path(__file__).parent / "fixtures" / "js_sdk_rows.json").read_text()
)


def replay(
    laminar: Laminar, scenario: str, corpus: dict[str, list[dict[str, Any]]] = FIXTURES
) -> dict[str, list[ReadableSpan]]:
    recorder = BraintrustSpanRecorder(laminar.processor, laminar.provider, bridge_version="0.54.0")
    recorder.on_rows(json.loads(json.dumps(corpus[scenario])))
    spans: dict[str, list[ReadableSpan]] = {}
    for span in laminar.spans():
        spans.setdefault(span.name, []).append(span)
    return spans


def messages(span: ReadableSpan, key: str) -> list[Any]:
    return json.loads(str(attrs(span)[key]))


def test_traced_tree(laminar: Laminar) -> None:
    spans = replay(laminar, "traced")
    (agent,), (search,), (llm,) = spans["agent"], spans["search"], spans["llm-call"]
    rows = {r["span_attributes"]["name"]: r for r in FIXTURES["traced"]}
    assert ids(agent).span_id == int(rows["agent"]["span_id"], 16)
    assert ids(agent).trace_id == int(rows["agent"]["root_span_id"], 16)
    for child in (search, llm):
        assert parent_id(child) == ids(agent).span_id
        assert ids(child).trace_id == ids(agent).trace_id
    assert attrs(search)[SPAN_PATH] == ("agent", "search")
    assert attrs(agent)[SPAN_BRIDGE_NAME] == "braintrust"

    assert attrs(agent)[SPAN_TYPE] == "DEFAULT"
    assert json.loads(attrs(agent)[SPAN_INPUT]) == {"q": "hello"}
    assert json.loads(attrs(agent)[SPAN_OUTPUT]) == "hi"
    assert attrs(agent)[f"{ASSOCIATION_PROPERTIES}.session_id"] == "s-1"
    assert attrs(agent)[f"{ASSOCIATION_PROPERTIES}.user_id"] == "u-1"
    assert attrs(agent)[f"{ASSOCIATION_PROPERTIES}.tags"] == ("t1",)
    assert attrs(agent)[f"{ASSOCIATION_PROPERTIES}.metadata.env"] == "test"
    assert f"{ASSOCIATION_PROPERTIES}.metadata.session_id" not in attrs(agent)

    assert attrs(search)[SPAN_TYPE] == "TOOL"
    assert attrs(search)["gen_ai.tool.name"] == "search"

    assert attrs(llm)[SPAN_TYPE] == "LLM"
    assert messages(llm, "gen_ai.input.messages") == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]
    assert messages(llm, "gen_ai.output.messages") == [{"role": "assistant", "content": "hi"}]
    assert attrs(llm)["gen_ai.request.model"] == "gpt-4o"
    assert attrs(llm)["gen_ai.system"] == "openai"
    assert attrs(llm)["gen_ai.usage.input_tokens"] == 3
    assert attrs(llm)["gen_ai.usage.output_tokens"] == 2
    assert attrs(llm)["llm.usage.total_tokens"] == 5
    # Not a root: its metadata stays on the span, not the trace.
    assert not any(k.startswith(f"{ASSOCIATION_PROPERTIES}.metadata") for k in attrs(llm))


def test_traced_error(laminar: Laminar) -> None:
    (boom,) = replay(laminar, "traced_error")["boom"]
    assert boom.status.status_code.name == "ERROR"
    assert boom.status.description == "ValueError: bad input"
    (event,) = boom.events
    assert event.name == "exception"
    event_attrs = dict(event.attributes or {})
    assert event_attrs["exception.type"] == "ValueError"
    assert event_attrs["exception.message"] == "bad input"
    assert str(event_attrs["exception.stacktrace"]).startswith("Traceback")


def test_logger_log(laminar: Laminar) -> None:
    (root,) = replay(laminar, "logger_log")["root"]
    assert json.loads(attrs(root)[SPAN_INPUT]) == {"q": "x"}
    assert attrs(root)[f"{ASSOCIATION_PROPERTIES}.user_id"] == "u-2"
    assert attrs(root)[f"{ASSOCIATION_PROPERTIES}.tags"] == ("direct",)


def test_wrap_openai_tool_loop(laminar: Laminar) -> None:
    spans = replay(laminar, "wrap_openai_tools")
    (loop,) = spans["tool_loop"]
    first, second = spans["Chat Completion"]
    for llm in (first, second):
        assert parent_id(llm) == ids(loop).span_id
        assert attrs(llm)["gen_ai.request.model"] == "gpt-4o-mini"
        assert attrs(llm)["gen_ai.system"] == "openai"
        assert json.loads(attrs(llm)["gen_ai.tool.definitions"])[0]["function"]["name"] == (
            "get_weather"
        )
        assert attrs(llm)["gen_ai.usage.input_tokens"] == 20
        assert attrs(llm)["gen_ai.usage.cache_read.input_tokens"] == 4
        assert attrs(llm)["gen_ai.usage.reasoning.output_tokens"] == 2
        assert "time_to_first_token" in json.loads(attrs(llm)["braintrust.metrics"])
    assert attrs(first)["gen_ai.request.temperature"] == 0.2
    tool_call = {
        "role": "assistant",
        "content": [
            {
                "type": "tool_call",
                "id": "call_1",
                "name": "get_weather",
                "arguments": '{"city": "Paris"}',
            }
        ],
    }
    assert messages(first, "gen_ai.output.messages") == [tool_call]
    # The assistant turn hashes the same as an output and in the next input.
    assert messages(second, "gen_ai.input.messages") == [
        {"role": "user", "content": "Weather in Paris?"},
        tool_call,
        {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
    ]
    assert messages(second, "gen_ai.output.messages") == [
        {"role": "assistant", "content": "It is sunny in Paris."}
    ]


def test_wrap_openai_stream(laminar: Laminar) -> None:
    (llm,) = replay(laminar, "wrap_openai_stream")["Chat Completion"]
    assert messages(llm, "gen_ai.output.messages") == [{"role": "assistant", "content": "Hello"}]
    assert attrs(llm)["gen_ai.usage.output_tokens"] == 2
    assert json.loads(attrs(llm)["braintrust.metadata"])["stream"] is True


def test_wrap_openai_responses(laminar: Laminar) -> None:
    (llm,) = replay(laminar, "wrap_openai_responses")["openai.responses.create"]
    assert messages(llm, "gen_ai.input.messages") == [
        {"role": "system", "content": "Be nice"},
        {"role": "user", "content": "Hi"},
    ]
    assert messages(llm, "gen_ai.output.messages") == [{"role": "assistant", "content": "Hi!"}]
    assert attrs(llm)["gen_ai.request.model"] == "gpt-4.1-mini"
    assert attrs(llm)["gen_ai.usage.input_tokens"] == 10


def test_wrap_openai_responses_tool_loop(laminar: Laminar) -> None:
    spans = replay(laminar, "wrap_openai_responses_tools")
    # Braintrust also logs a tool span for the `function_call` item, without
    # output; only the app's own `get_weather` span is bridged.
    assert sorted(spans) == ["get_weather", "openai.responses.create", "tool_loop"]
    (tool,) = spans["get_weather"]
    (root,) = spans["tool_loop"]
    assert parent_id(tool) == ids(root).span_id
    assert attrs(tool)[SPAN_OUTPUT] == json.dumps("sunny")
    first, second = spans["openai.responses.create"]
    assert messages(first, "gen_ai.output.messages") == [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                }
            ],
        }
    ]
    assert messages(second, "gen_ai.input.messages")[-1]["role"] == "tool"


def test_wrap_anthropic_tool_loop(laminar: Laminar) -> None:
    first, second = replay(laminar, "wrap_anthropic_tools")["anthropic.messages.create"]
    # Braintrust appends `system` after the messages; it goes first.
    assert messages(first, "gen_ai.input.messages") == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Weather in Paris?"},
    ]
    tool_call = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me check."},
            {
                "type": "tool_call",
                "id": "toolu_1",
                "name": "get_weather",
                "arguments": {"city": "Paris"},
            },
        ],
    }
    assert messages(first, "gen_ai.output.messages") == [tool_call]
    assert messages(second, "gen_ai.input.messages")[1:] == [
        tool_call,
        {"role": "tool", "content": "sunny", "tool_call_id": "toolu_1"},
    ]
    assert attrs(first)["gen_ai.system"] == "anthropic"
    assert attrs(first)["gen_ai.request.max_tokens"] == 100
    assert attrs(first)["gen_ai.response.model"] == "claude-sonnet-4-5"
    # Braintrust's prompt tokens already include cache reads and writes.
    assert attrs(first)["gen_ai.usage.input_tokens"] == 37
    assert attrs(first)["gen_ai.usage.cache_read.input_tokens"] == 5
    assert attrs(first)["gen_ai.usage.cache_write.input_tokens"] == 2
    assert attrs(first)["gen_ai.usage.output_tokens"] == 10


def test_langchain_handler(laminar: Laminar) -> None:
    first, second = replay(laminar, "langchain_openai_tools")["ChatOpenAI"]
    (tool,) = replay(laminar, "langchain_openai_tools")["get_weather"][:1]
    assert attrs(first)["gen_ai.request.model"] == "gpt-4o-mini"
    assert attrs(first)["gen_ai.response.model"] == "gpt-4o-mini-2024-07-18"
    assert attrs(first)["gen_ai.request.temperature"] == 0.1
    assert attrs(first)["gen_ai.usage.input_tokens"] == 20
    assert messages(first, "gen_ai.input.messages") == [
        {"role": "user", "content": "Weather in Paris?"}
    ]
    assert messages(second, "gen_ai.input.messages") == [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "get_weather",
                    "arguments": {"city": "Paris"},
                }
            ],
        },
        {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
    ]
    assert messages(second, "gen_ai.output.messages") == [
        {"role": "assistant", "content": "It is sunny in Paris."}
    ]
    assert attrs(tool)[SPAN_TYPE] == "TOOL"
    # The handler's own keys are not the user's trace metadata.
    assert not any(k.startswith(f"{ASSOCIATION_PROPERTIES}.metadata") for k in attrs(tool))


def test_split_flush_is_one_span(laminar: Laminar) -> None:
    (long,) = replay(laminar, "split_flush")["long"]
    assert json.loads(attrs(long)[SPAN_INPUT]) == "question"
    assert json.loads(attrs(long)[SPAN_OUTPUT]) == "answer"
    assert attrs(long)[f"{ASSOCIATION_PROPERTIES}.metadata.step"] == 2


def test_feedback_and_experiments(laminar: Laminar) -> None:
    spans = replay(laminar, "feedback")
    assert list(spans) == ["answer"]
    assert json.loads(attrs(spans["answer"][0])["braintrust.scores"]) == {"correct": 1}
    laminar.exporter.clear()
    assert replay(laminar, "experiment") == {}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("77bf8ad11a3f7643", 0x77BF8AD11A3F7643),
        ("1f7f8c59-6b5a-4d0e-9f5c-0b2f1e7a9c11", fnv1a_64("1f7f8c59-6b5a-4d0e-9f5c-0b2f1e7a9c11")),
    ],
)
def test_span_ids(value: str, expected: int) -> None:
    assert span_id_of(value) == expected


def test_trace_ids() -> None:
    assert trace_id_of("b682fce82a8b37c9903ff41c7aad3f32") == 0xB682FCE82A8B37C9903FF41C7AAD3F32
    assert trace_id_of("1f7f8c59-6b5a-4d0e-9f5c-0b2f1e7a9c11") == 0x1F7F8C596B5A4D0E9F5C0B2F1E7A9C11


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("Error: boom\n    at f (a.js:1:2)", ("Error", "boom")),
        ("TypeError: x is not a function", ("TypeError", "x is not a function")),
        ("something broke", ("Error", "something broke")),
        ("timeout", ("Error", "timeout")),
        (
            'Traceback (most recent call last):\n  File "a.py", line 1, in f\nValueError\n',
            ("ValueError", ""),
        ),
        ("TypeError\n    at f (a.js:1:2)", ("TypeError", "")),
        # A multi-line message and a note: the exception line isn't the last.
        (
            'Traceback (most recent call last):\n  File "a.py", line 1, in f\n'
            + "ValueError: first line\nsecond\n",
            ("ValueError", "first line\nsecond"),
        ),
        (
            'Traceback (most recent call last):\n  File "a.py", line 1, in f\n'
            + "ValueError\nnote\n",
            ("ValueError", "note"),
        ),
        # A chained exception: the last traceback's exception.
        (
            'Traceback (most recent call last):\n  File "a.py", line 1, in f\n'
            + "KeyError: 'k'\n\nThe above exception was the direct cause of the "
            + "following exception:\n\nTraceback (most recent call last):\n"
            + '  File "a.py", line 2, in g\nRuntimeError: outer\n',
            ("RuntimeError", "outer"),
        ),
        # An exception group (asyncio's `TaskGroup`): the group's own line.
        (
            "  + Exception Group Traceback (most recent call last):\n"
            + '  |   File "a.py", line 1, in f\n'
            + "  | ExceptionGroup: many (2 sub-exceptions)\n"
            + "  | a note\n"
            + "  +-+---------------- 1 ----------------\n"
            + "    | ValueError: a\n"
            + "    +---------------- 2 ----------------\n"
            + "    | TypeError: b\n"
            + "    +------------------------------------\n",
            ("ExceptionGroup", "many (2 sub-exceptions)\na note"),
        ),
        ({"code": 1}, ("Error", '{"code":1}')),
    ],
)
def test_exception_attributes(error: Any, expected: tuple[str, str]) -> None:
    out = exception_attributes(error)
    assert (out["exception.type"], out["exception.message"]) == expected
    assert error_status_message(error) == (
        f"{expected[0]}: {expected[1]}" if expected[1] else expected[0]
    )


# --- rows from the JS SDK ------------------------------------------------------


def test_js_traced_tree(laminar: Laminar) -> None:
    spans = replay(laminar, "traced", JS_FIXTURES)
    (agent,), (search,), (llm,) = spans["agent"], spans["search"], spans["llm-call"]
    rows = {r["span_attributes"]["name"]: r for r in JS_FIXTURES["traced"]}
    assert ids(agent).span_id == int(rows["agent"]["span_id"], 16)
    assert ids(agent).trace_id == int(rows["agent"]["root_span_id"], 16)
    for child in (search, llm):
        assert parent_id(child) == ids(agent).span_id
    assert attrs(search)[SPAN_TYPE] == "TOOL"
    assert attrs(llm)[SPAN_TYPE] == "LLM"
    assert attrs(agent)[f"{ASSOCIATION_PROPERTIES}.session_id"] == "s-1"


def test_js_error(laminar: Laminar) -> None:
    (boom,) = replay(laminar, "traced_error", JS_FIXTURES)["boom"]
    assert boom.status.status_code.name == "ERROR"
    (event,) = boom.events
    assert event.attributes is not None
    assert event.attributes["exception.type"] == "Error"
    assert event.attributes["exception.message"] == "bad input"


def test_js_responses_instructions_are_the_system_message(laminar: Laminar) -> None:
    # The JS wrapper keeps `instructions` in metadata only.
    (llm,) = replay(laminar, "wrap_openai_responses", JS_FIXTURES)["openai.responses.create"]
    assert messages(llm, "gen_ai.input.messages") == [
        {"role": "system", "content": "Be nice"},
        {"role": "user", "content": "Hi"},
    ]


def test_js_responses_tool_loop(laminar: Laminar) -> None:
    spans = replay(laminar, "wrap_openai_responses_tools", JS_FIXTURES)
    assert sorted(spans) == ["get_weather", "openai.responses.create", "responses_tool_loop"]
    first, second = spans["openai.responses.create"]
    assert messages(first, "gen_ai.output.messages")[0]["content"][0]["type"] == "tool_call"
    assert messages(second, "gen_ai.input.messages")[-1] == {
        "role": "tool",
        "content": "sunny",
        "tool_call_id": "call_1",
    }


def test_js_anthropic_tool_loop(laminar: Laminar) -> None:
    first, _ = replay(laminar, "wrap_anthropic_tools", JS_FIXTURES)["anthropic.messages.create"]
    assert messages(first, "gen_ai.input.messages")[0] == {"role": "system", "content": "Be brief"}
    assert attrs(first)["gen_ai.usage.input_tokens"] == 37


@pytest.mark.parametrize("scenario", ["feedback", "experiment", "split_flush", "logger_log"])
def test_js_scenarios_match_python(laminar: Laminar, scenario: str) -> None:
    js = {name: len(spans) for name, spans in replay(laminar, scenario, JS_FIXTURES).items()}
    laminar.exporter.clear()
    py = {name: len(spans) for name, spans in replay(laminar, scenario).items()}
    assert js == py
