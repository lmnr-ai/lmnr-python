"""Recorded LangSmith runs, replayed through the bridge's recorder.

`fixtures/python_sdk_payloads.json` holds what langsmith 0.16.2 handed to
`Client._create_run` / `_update_run` (the bridge's tap point) for each
integration; see `bridges/langsmith/AGENTS.md` for how to re-record it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan

from lmnr.opentelemetry_lib.bridges.langsmith.runs import (
    LangSmithRunRecorder,
    span_id_for,
    trace_id_for,
)
from lmnr.opentelemetry_lib.tracing.attributes import (
    ASSOCIATION_PROPERTIES,
    SPAN_BRIDGE_NAME,
    SPAN_INPUT,
    SPAN_OUTPUT,
    SPAN_PATH,
    SPAN_TYPE,
)

from .conftest import Laminar, ids, parent_id

FIXTURES: dict[str, list[dict[str, Any]]] = json.loads(
    (Path(__file__).parent / "fixtures" / "python_sdk_payloads.json").read_text()
)


def replay(laminar: Laminar, scenario: str) -> dict[str, list[ReadableSpan]]:
    recorder = LangSmithRunRecorder(laminar.processor, laminar.provider, bridge_version="0.16.2")
    for record in FIXTURES[scenario]:
        run = json.loads(json.dumps(record["run"]))
        if record["op"] == "create":
            recorder.on_create(run, Context())
        else:
            recorder.on_update(run)
    spans: dict[str, list[ReadableSpan]] = {}
    for span in laminar.spans():
        spans.setdefault(span.name, []).append(span)
    return spans


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def messages(span: ReadableSpan, key: str) -> list[Any]:
    return json.loads(str(attrs(span)[key]))


def test_traceable(laminar: Laminar) -> None:
    spans = replay(laminar, "traceable")
    agent, search, llm = spans["agent"][0], spans["search"][0], spans["llm"][0]

    root_create = FIXTURES["traceable"][0]["run"]
    assert ids(agent).trace_id == trace_id_for(root_create["trace_id"])
    assert ids(agent).span_id == span_id_for(root_create["id"])
    assert agent.parent is None
    assert parent_id(search) == ids(agent).span_id
    assert parent_id(llm) == ids(agent).span_id
    assert attrs(llm)[SPAN_PATH] == ("agent", "llm")

    assert attrs(agent)[SPAN_TYPE] == "DEFAULT"
    assert attrs(search)[SPAN_TYPE] == "TOOL"
    assert attrs(llm)[SPAN_TYPE] == "LLM"
    assert attrs(agent)[SPAN_BRIDGE_NAME] == "langsmith"
    assert json.loads(attrs(search)[SPAN_INPUT]) == {"query": "hello"}
    assert json.loads(attrs(search)[SPAN_OUTPUT]) == {"output": ["a", "b"]}

    llm_attrs = attrs(llm)
    assert messages(llm, "gen_ai.input.messages") == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]
    assert messages(llm, "gen_ai.output.messages") == [{"role": "assistant", "content": "hi"}]
    assert llm_attrs["gen_ai.request.model"] == "gpt-4o"
    assert llm_attrs["gen_ai.system"] == "openai"
    assert llm_attrs["gen_ai.usage.input_tokens"] == 3
    assert llm_attrs["gen_ai.usage.output_tokens"] == 2
    assert llm_attrs["llm.usage.total_tokens"] == 5

    # Session / user from metadata on every span; run metadata itself is not
    # recorded, as in the LangChain instrumentation.
    for span in (agent, search, llm):
        assert attrs(span)[f"{ASSOCIATION_PROPERTIES}.session_id"] == "s-1"
        assert attrs(span)[f"{ASSOCIATION_PROPERTIES}.user_id"] == "u-1"
        assert attrs(span)[f"{ASSOCIATION_PROPERTIES}.tags"] == ("t1",)
        assert not any(k.startswith(f"{ASSOCIATION_PROPERTIES}.metadata.") for k in attrs(span))


def test_error(laminar: Laminar) -> None:
    span = replay(laminar, "traceable_error")["boom"][0]
    [event] = span.events
    assert event.name == "exception"
    assert dict(event.attributes or {})["exception.type"] == "ValueError"
    # As the LangChain instrumentation records a failed run
    assert attrs(span)["error.type"] == "ValueError"
    assert dict(event.attributes or {})["exception.message"] == "bad input"
    assert "Traceback" in str(dict(event.attributes or {})["exception.stacktrace"])


def test_wrap_openai_tool_loop(laminar: Laminar) -> None:
    first, second = replay(laminar, "wrap_openai_tools")["ChatOpenAI"]
    a = attrs(first)
    assert a["gen_ai.request.model"] == "gpt-4o-mini"
    assert a["gen_ai.response.model"] == "gpt-4o-mini-2024-07-18"
    assert a["gen_ai.request.temperature"] == 0.2
    assert a["gen_ai.usage.input_tokens"] == 20
    assert a["gen_ai.usage.cache_read.input_tokens"] == 4
    assert a["gen_ai.usage.reasoning.output_tokens"] == 2
    tools = json.loads(str(a["gen_ai.tool.definitions"]))
    assert tools[0]["function"]["name"] == "get_weather"
    output = messages(first, "gen_ai.output.messages")
    assert output == [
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
    # The tool-call turn is identical in call 2's history, so Laminar's
    # transcript dedups it.
    history = messages(second, "gen_ai.input.messages")
    assert history[1] == output[0]
    assert history[2] == {"role": "tool", "content": "sunny", "tool_call_id": "call_1"}


def test_wrap_openai_stream(laminar: Laminar) -> None:
    span = replay(laminar, "wrap_openai_stream")["ChatOpenAI"][0]
    assert messages(span, "gen_ai.output.messages") == [{"role": "assistant", "content": "Hello"}]
    assert attrs(span)["gen_ai.usage.input_tokens"] == 7
    assert attrs(span)["gen_ai.usage.output_tokens"] == 2


def test_wrap_openai_responses(laminar: Laminar) -> None:
    span = replay(laminar, "wrap_openai_responses")["ChatOpenAI"][0]
    assert messages(span, "gen_ai.input.messages") == [
        {"role": "system", "content": "Be nice"},
        {"role": "user", "content": "Hi"},
    ]
    assert messages(span, "gen_ai.output.messages") == [{"role": "assistant", "content": "Hi!"}]


def test_wrap_anthropic_tool_loop(laminar: Laminar) -> None:
    first, second = replay(laminar, "wrap_anthropic_tools")["ChatAnthropic"]
    a = attrs(first)
    assert a["gen_ai.system"] == "anthropic"
    assert a["gen_ai.request.max_tokens"] == 100
    # LangSmith's input tokens already include cache reads and writes.
    assert a["gen_ai.usage.input_tokens"] == 37
    assert a["gen_ai.usage.cache_read.input_tokens"] == 5
    assert a["gen_ai.usage.cache_write.input_tokens"] == 2
    assert json.loads(str(a["gen_ai.tool.definitions"]))[0]["name"] == "get_weather"
    assert messages(first, "gen_ai.input.messages")[0] == {"role": "system", "content": "Be brief"}
    output = messages(first, "gen_ai.output.messages")
    assert output[0]["content"][1] == {
        "type": "tool_call",
        "id": "toolu_1",
        "name": "get_weather",
        "arguments": '{"city":"Paris"}',
    }
    history = messages(second, "gen_ai.input.messages")
    assert history[-1] == {"role": "tool", "content": "sunny", "tool_call_id": "toolu_1"}


def test_langchain(laminar: Laminar) -> None:
    spans = replay(laminar, "langchain_openai_tools")
    # The nested unnamed lambda (`RunnableLambda`) is glue and gets no span;
    # the root `RunnableSequence` stays, as in the LangChain instrumentation.
    assert "RunnableLambda" not in spans
    root = spans["RunnableSequence"][0]
    agent = spans["weather_agent"][0]
    assert parent_id(agent) == ids(root).span_id
    first, second = spans["ChatOpenAI"]
    tool = spans["get_weather"][0]
    assert parent_id(first) == ids(agent).span_id
    assert attrs(first)[SPAN_PATH] == ("RunnableSequence", "weather_agent", "ChatOpenAI")

    # Chain payloads keep only small known keys, so these chains have none.
    assert SPAN_INPUT not in attrs(root) and SPAN_OUTPUT not in attrs(root)
    assert SPAN_INPUT not in attrs(agent)
    # Tool payloads are kept.
    assert json.loads(attrs(tool)[SPAN_INPUT]) == {"city": "Paris"}

    a = attrs(first)
    assert a[SPAN_TYPE] == "LLM"
    assert a["gen_ai.system"] == "openai"
    assert a["gen_ai.request.model"] == "gpt-4o-mini"
    assert a["gen_ai.response.model"] == "gpt-4o-mini-2024-07-18"
    assert a["gen_ai.request.temperature"] == 0.1
    assert a["gen_ai.usage.input_tokens"] == 20
    assert a["gen_ai.usage.cache_read.input_tokens"] == 4
    assert json.loads(str(a["gen_ai.tool.definitions"]))[0]["function"]["name"] == "get_weather"
    assert a["gen_ai.response.finish_reasons"] == ("tool_call",)
    assert messages(first, "gen_ai.input.messages") == [
        {"role": "user", "content": "Weather in Paris?"}
    ]
    output = messages(first, "gen_ai.output.messages")
    assert output == [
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
        }
    ]
    history = messages(second, "gen_ai.input.messages")
    assert history[1] == output[0]
    assert history[2] == {"role": "tool", "content": "sunny", "tool_call_id": "call_1"}

    # LangChain's thread id is the session; step tags are dropped.
    assert a[f"{ASSOCIATION_PROPERTIES}.session_id"] == "th-1"
    assert attrs(agent)[f"{ASSOCIATION_PROPERTIES}.tags"] == ("lc-tag",)
    # Run metadata is not recorded, as in the LangChain instrumentation.
    assert not any(k.startswith(f"{ASSOCIATION_PROPERTIES}.metadata.") for k in attrs(root))

    # The LangChain instrumentation's GenAI operations: the root invokes an
    # agent, nested chains execute a task.
    assert attrs(root)["gen_ai.operation.name"] == "invoke_agent"
    assert attrs(root)["gen_ai.agent.name"] == "RunnableSequence"
    assert attrs(root)["gen_ai.agent.id"] == attrs(root)["langsmith.run.id"]
    assert attrs(agent)["gen_ai.operation.name"] == "execute_task"
    assert "gen_ai.agent.name" not in attrs(agent)
    assert attrs(tool)["gen_ai.operation.name"] == "execute_tool"


def test_langgraph(laminar: Laminar) -> None:
    spans = replay(laminar, "langgraph")
    graph, plan, act = spans["LangGraph"][0], spans["plan"][0], spans["act"][0]
    assert parent_id(plan) == ids(graph).span_id
    assert parent_id(act) == ids(graph).span_id
    # Graph state: only the small keys stay, `messages` is dropped.
    assert json.loads(attrs(plan)[SPAN_INPUT]) == {"steps_taken": 0}
    assert json.loads(attrs(act)[SPAN_OUTPUT]) == {"steps_taken": 2}
    for span in (graph, plan, act):
        assert attrs(span)[f"{ASSOCIATION_PROPERTIES}.session_id"] == "thread-42"
        assert f"{ASSOCIATION_PROPERTIES}.tags" not in attrs(span)
    assert attrs(graph)["gen_ai.operation.name"] == "invoke_agent"
    assert attrs(graph)["gen_ai.agent.name"] == "LangGraph"
    assert attrs(plan)["gen_ai.operation.name"] == "execute_task"


LANGCHAIN_EXTRA = {"runtime": {"library": "langchain-core"}}


def _record(laminar: Laminar, *runs: dict[str, Any]) -> dict[str, ReadableSpan]:
    """Each run sent complete, in order (parents first)."""
    recorder = LangSmithRunRecorder(laminar.processor, laminar.provider, bridge_version="0.16.2")
    for run in runs:
        recorder.on_create(
            {
                "start_time": "2026-12-01T00:00:00+00:00",
                "end_time": "2026-12-01T00:00:01+00:00",
                **run,
                "trace_id": runs[0]["id"],
            },
            Context(),
        )
    return {span.name: span for span in laminar.spans()}


def _ai_message(content: str, usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "lc": 1,
        "type": "constructor",
        "id": ["langchain", "schema", "messages", "AIMessage"],
        "kwargs": {"content": content, "type": "ai", "usage_metadata": usage},
    }


def test_langchain_llm_run_matches_the_instrumentation(laminar: Laminar) -> None:
    # A batch of two generations: usage and finish reasons over all of them,
    # thinking settings from the invocation params, and no response model when
    # the result doesn't report one (the request model doesn't stand in)
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "input_token_details": {"cache_read": 2},
        "output_token_details": {"reasoning": 1},
    }
    spans = _record(
        laminar,
        {
            "id": "00000000-0000-0000-0000-000000000001",
            "name": "ChatAnthropic",
            "run_type": "llm",
            "inputs": {"messages": [[{"role": "user", "content": "hi"}]]},
            "outputs": {
                "generations": [
                    [
                        {
                            "text": "a",
                            "generation_info": {"stop_reason": "end_turn"},
                            "message": _ai_message("a", usage),
                        }
                    ],
                    [
                        {
                            "text": "b",
                            "generation_info": {"stop_reason": "max_tokens"},
                            "message": _ai_message("b", usage),
                        }
                    ],
                ]
            },
            "extra": {
                **LANGCHAIN_EXTRA,
                "metadata": {"ls_provider": "anthropic", "ls_model_name": "claude-x"},
                "invocation_params": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            },
        },
    )
    a = attrs(spans["ChatAnthropic"])
    assert a["gen_ai.usage.input_tokens"] == 20
    assert a["gen_ai.usage.output_tokens"] == 10
    assert a["llm.usage.total_tokens"] == 30
    assert a["gen_ai.usage.cache_read.input_tokens"] == 4
    assert a["gen_ai.usage.reasoning.output_tokens"] == 2
    assert a["gen_ai.response.finish_reasons"] == ("stop", "length")
    assert a["gen_ai.request.thinking_type"] == "enabled"
    assert a["gen_ai.request.thinking_budget"] == 1024
    assert a["gen_ai.request.model"] == "claude-x"
    assert "gen_ai.response.model" not in a
    assert a["gen_ai.system"] == "anthropic"


def test_prompt_and_parser_payloads_are_not_recorded(laminar: Laminar) -> None:
    # Prompt templates and output parsers carry the rendered prompt and the
    # whole AI message; like chains, only known-small keys would stay
    root_id = "00000000-0000-0000-0000-000000000001"
    spans = _record(
        laminar,
        {"id": root_id, "name": "chain", "run_type": "chain", "extra": LANGCHAIN_EXTRA},
        {
            "id": "00000000-0000-0000-0000-000000000002",
            "parent_run_id": root_id,
            "name": "ChatPromptTemplate",
            "run_type": "prompt",
            "inputs": {"question": "q", "steps_taken": 1},
            "outputs": {"output": {"messages": [{"role": "user", "content": "q"}]}},
            "extra": LANGCHAIN_EXTRA,
        },
        {
            "id": "00000000-0000-0000-0000-000000000003",
            "parent_run_id": root_id,
            "name": "StrOutputParser",
            "run_type": "parser",
            "inputs": {"input": _ai_message("answer", {})},
            "outputs": {"output": "answer"},
            "extra": LANGCHAIN_EXTRA,
        },
    )
    prompt, parser = attrs(spans["ChatPromptTemplate"]), attrs(spans["StrOutputParser"])
    assert json.loads(prompt[SPAN_INPUT]) == {"steps_taken": 1}
    assert SPAN_OUTPUT not in prompt
    assert SPAN_INPUT not in parser and SPAN_OUTPUT not in parser
    assert prompt["gen_ai.operation.name"] == "execute_task"


def test_langchain_root_under_a_traceable_is_an_agent(laminar: Laminar) -> None:
    # A chain called from a `@traceable` is the root of its LangChain run
    # tree, where the LangChain instrumentation would start: kept even when
    # it is glue, and an agent
    root_id = "00000000-0000-0000-0000-000000000001"
    seq_id = "00000000-0000-0000-0000-000000000002"
    spans = _record(
        laminar,
        {"id": root_id, "name": "outer", "run_type": "chain"},
        {
            "id": seq_id,
            "parent_run_id": root_id,
            "name": "RunnableSequence",
            "run_type": "chain",
            "extra": LANGCHAIN_EXTRA,
        },
        {
            "id": "00000000-0000-0000-0000-000000000003",
            "parent_run_id": seq_id,
            "name": "RunnableLambda",
            "run_type": "chain",
            "extra": LANGCHAIN_EXTRA,
        },
    )
    assert sorted(spans) == ["RunnableSequence", "outer"]
    assert "gen_ai.operation.name" not in attrs(spans["outer"])
    assert attrs(spans["RunnableSequence"])["gen_ai.operation.name"] == "invoke_agent"


@pytest.mark.parametrize("scenario", sorted(FIXTURES))
def test_every_run_becomes_one_span(laminar: Laminar, scenario: str) -> None:
    spans = replay(laminar, scenario)
    created = {r["run"]["id"] for r in FIXTURES[scenario] if r["op"] == "create"}
    glue = {
        r["run"]["id"]
        for r in FIXTURES[scenario]
        if r["op"] == "create" and r["run"]["name"] == "RunnableLambda"
    }
    emitted = [attrs(s)["langsmith.run.id"] for group in spans.values() for s in group]
    assert sorted(emitted) == sorted(created - glue)
