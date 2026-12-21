import json
import os
from collections.abc import AsyncIterator, Callable, Iterator
from types import SimpleNamespace
from typing import Annotated, Any, TypedDict, cast

import httpx
import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import Tool, tool
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from opentelemetry import context as context_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import SecretStr
from typing_extensions import override

from lmnr import InstrumentOptions, Laminar, observe
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.langchain import callback_handler
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.langgraph import (
    async_wrap_pregel_stream,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.context_keys import (
    LANGGRAPH_TOPOLOGY,
)
from lmnr.opentelemetry_lib.tracing.instrument_options import set_instrument_options


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def assistant(state: AgentState) -> AgentState:
    return {"messages": [AIMessage(content="Hello, how can I help you?")]}


def get_current_weather(location: str) -> str:
    return f"The weather in {location} is sunny."


tools = [
    Tool(
        name="get_current_weather",
        description="Get the current weather in a given location",
        func=get_current_weather,
    )
]

EXPECTED_NODES = [
    {"id": "__start__", "name": "__start__", "metadata": None},
    {"id": "assistant", "name": "assistant", "metadata": None},
    {"id": "tools", "name": "tools", "metadata": None},
    {"id": "__end__", "name": "__end__", "metadata": None},
]
EXPECTED_EDGES = [
    {"source": "__start__", "target": "assistant", "conditional": False},
    {"source": "assistant", "target": "tools", "conditional": True},
    {"source": "assistant", "target": "__end__", "conditional": True},
    {"source": "tools", "target": "assistant", "conditional": False},
]
NODES_KEY = "lmnr.association.properties.langgraph.nodes"
EDGES_KEY = "lmnr.association.properties.langgraph.edges"


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def _span(spans: tuple[ReadableSpan, ...] | list[ReadableSpan], name: str) -> ReadableSpan:
    return next(span for span in spans if span.name == name)


def _span_id(span: ReadableSpan) -> int:
    assert span.context is not None
    return span.context.span_id


@pytest.fixture
def instrument_options() -> Iterator[Callable[[InstrumentOptions], None]]:
    # What `Laminar.initialize(instrument_options=...)` sets; the session
    # fixture initializes once, so tests set the options directly
    yield set_instrument_options
    set_instrument_options(None)


def _parent_id(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent is not None else None


def _build_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    graph_builder = StateGraph(AgentState)
    _ = graph_builder.add_node("assistant", assistant)  # pyright: ignore[reportUnknownMemberType]
    _ = graph_builder.add_node("tools", ToolNode(tools))  # pyright: ignore[reportUnknownMemberType]
    _ = graph_builder.add_edge(START, "assistant")
    _ = graph_builder.add_conditional_edges("assistant", tools_condition)
    _ = graph_builder.add_edge("tools", "assistant")
    return graph_builder.compile()  # pyright: ignore[reportUnknownMemberType]


def _assert_graph_spans(span_exporter: InMemorySpanExporter) -> None:
    spans = span_exporter.get_finished_spans()
    # The graph run, the `assistant` node and the `tools_condition` branch
    assert len(spans) == 3
    workflow_span = _span(spans, "LangGraph.workflow")
    assistant_span = _span(spans, "execute_task assistant")
    condition_span = _span(spans, "execute_task tools_condition")

    assert workflow_span.parent is None
    assert _parent_id(assistant_span) == _span_id(workflow_span)
    assert _parent_id(condition_span) == _span_id(assistant_span)
    assert len({_span_id(span) for span in spans}) == 3
    assert len({cast(Any, span.context).trace_id for span in spans}) == 1

    workflow_attrs = _attrs(workflow_span)
    assert workflow_attrs["lmnr.span.type"] == "DEFAULT"
    assert workflow_attrs["gen_ai.operation.name"] == "invoke_agent"
    assert workflow_attrs["gen_ai.agent.name"] == "LangGraph"
    assert workflow_attrs["lmnr.span.instrumentation_scope.name"] == "langchain"
    assert workflow_attrs["lmnr.span.path"] == ("LangGraph.workflow",)
    # Graph state is not recorded: messages are already on the LLM spans
    assert "lmnr.span.input" not in workflow_attrs
    assert "lmnr.span.output" not in workflow_attrs
    assert json.loads(cast(str, workflow_attrs[NODES_KEY])) == EXPECTED_NODES
    workflow_edges = json.loads(cast(str, workflow_attrs[EDGES_KEY]))
    assert len(workflow_edges) == 4
    assert all(edge in workflow_edges for edge in EXPECTED_EDGES)

    assert _attrs(assistant_span)["gen_ai.operation.name"] == "execute_task"
    assert _attrs(assistant_span)["lmnr.span.path"] == (
        "LangGraph.workflow",
        "execute_task assistant",
    )
    # Chain spans keep only known-small state keys
    assert "lmnr.span.output" not in _attrs(condition_span)

    for span in (assistant_span, condition_span):
        assert NODES_KEY not in _attrs(span)
        assert EDGES_KEY not in _attrs(span)

    # The topology is only published while the graph runs
    assert LANGGRAPH_TOPOLOGY.get() is None


def test_langchain_langgraph(span_exporter: InMemorySpanExporter):
    graph = _build_graph()
    _res = graph.invoke({"messages": [HumanMessage(content="What is the weather in Tokyo?")]})  # pyright: ignore[reportUnknownMemberType]
    _assert_graph_spans(span_exporter)


@pytest.mark.asyncio
async def test_langchain_langgraph_async(span_exporter: InMemorySpanExporter):
    graph = _build_graph()
    _res = await graph.ainvoke(  # pyright: ignore[reportUnknownMemberType]
        {"messages": [HumanMessage(content="What is the weather in Tokyo?")]}
    )
    _assert_graph_spans(span_exporter)


def test_langchain_langgraph_stream(span_exporter: InMemorySpanExporter):
    graph = _build_graph()
    for _chunk in graph.stream(  # pyright: ignore[reportUnknownMemberType]
        {"messages": [HumanMessage(content="What is the weather in Tokyo?")]}
    ):
        # Caller code between steps does not see the topology
        assert LANGGRAPH_TOPOLOGY.get() is None
    _assert_graph_spans(span_exporter)


@pytest.mark.asyncio
async def test_langchain_langgraph_async_stream(span_exporter: InMemorySpanExporter):
    graph = _build_graph()
    async for _chunk in graph.astream(  # pyright: ignore[reportUnknownMemberType]
        {"messages": [HumanMessage(content="What is the weather in Tokyo?")]}
    ):
        assert LANGGRAPH_TOPOLOGY.get() is None
    _assert_graph_spans(span_exporter)


def test_langgraph_inside_observe(span_exporter: InMemorySpanExporter):
    graph = _build_graph()

    @observe(name="outer")
    def run() -> None:
        _ = graph.invoke({"messages": [HumanMessage(content="What is the weather in Tokyo?")]})  # pyright: ignore[reportUnknownMemberType]

    run()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4
    outer = _span(spans, "outer")
    workflow_span = _span(spans, "LangGraph.workflow")
    assert _parent_id(workflow_span) == _span_id(outer)
    assert _attrs(workflow_span)["lmnr.span.path"] == ("outer", "LangGraph.workflow")
    assert json.loads(cast(str, _attrs(workflow_span)[NODES_KEY])) == EXPECTED_NODES


def test_nested_graph_topology_only_on_root(span_exporter: InMemorySpanExporter):
    inner = _build_graph()

    def call_inner(state: AgentState) -> AgentState:
        return cast(AgentState, inner.invoke(state))  # pyright: ignore[reportUnknownMemberType]

    outer_builder = StateGraph(AgentState)
    _ = outer_builder.add_node("call_inner", call_inner)  # pyright: ignore[reportUnknownMemberType]
    _ = outer_builder.add_edge(START, "call_inner")
    outer = outer_builder.compile()  # pyright: ignore[reportUnknownMemberType]

    _ = outer.invoke({"messages": [HumanMessage(content="hi")]})  # pyright: ignore[reportUnknownMemberType]

    spans = span_exporter.get_finished_spans()
    roots = [span for span in spans if span.parent is None]
    assert len(roots) == 1
    root_nodes = json.loads(cast(str, _attrs(roots[0])[NODES_KEY]))
    assert [node["id"] for node in root_nodes] == ["__start__", "call_inner", "__end__"]
    for span in spans:
        if span is not roots[0]:
            assert NODES_KEY not in _attrs(span)


class TopicState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    topic: str


def test_graph_state_is_not_recorded(span_exporter: InMemorySpanExporter):
    def answer(state: TopicState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="Sunny")], "topic": state["topic"] + "!"}

    builder = StateGraph(TopicState)
    _ = builder.add_node("answer", answer)  # pyright: ignore[reportUnknownMemberType]
    _ = builder.add_edge(START, "answer")
    graph = builder.compile()  # pyright: ignore[reportUnknownMemberType]

    result = graph.invoke(  # pyright: ignore[reportUnknownMemberType]
        {"messages": [HumanMessage(content="Weather?")], "topic": "weather"}
    )
    # The graph itself still sees the messages
    assert [m.content for m in result["messages"]] == ["Weather?", "Sunny"]

    spans = span_exporter.get_finished_spans()
    root = _span(spans, "LangGraph.workflow")
    node = _span(spans, "execute_task answer")
    # Chain spans, the root included, drop everything but known-small keys
    for span in (root, node):
        assert "lmnr.span.input" not in _attrs(span)
        assert "lmnr.span.output" not in _attrs(span)


class StepState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    prompt: dict[str, Any]
    tools: list[str]
    maxSteps: int
    stepsTaken: int
    executionId: str


def test_chain_spans_keep_only_small_keys(span_exporter: InMemorySpanExporter):
    def step(state: StepState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="Done")], "stepsTaken": state["stepsTaken"] + 1}

    builder = StateGraph(StepState)
    _ = builder.add_node("step", step)  # pyright: ignore[reportUnknownMemberType]
    _ = builder.add_edge(START, "step")
    graph = builder.compile()  # pyright: ignore[reportUnknownMemberType]

    _ = graph.invoke(  # pyright: ignore[reportUnknownMemberType]
        {
            "messages": [HumanMessage(content="Go")],
            "prompt": {"messages": ["huge"], "model": "gpt-5", "thinkingEffort": "high"},
            "tools": ["search"],
            "maxSteps": 5,
            "stepsTaken": 0,
            "executionId": "exec-1",
        }
    )

    spans = span_exporter.get_finished_spans()
    small_input = {
        "maxSteps": 5,
        "stepsTaken": 0,
        "executionId": "exec-1",
        "prompt": {"model": "gpt-5", "thinkingEffort": "high"},
    }
    for name, output in (
        ("LangGraph.workflow", {**small_input, "stepsTaken": 1}),
        ("execute_task step", {"stepsTaken": 1}),
    ):
        attrs = _attrs(_span(spans, name))
        assert json.loads(cast(str, attrs["lmnr.span.input"])) == small_input
        assert json.loads(cast(str, attrs["lmnr.span.output"])) == output


def test_chain(span_exporter: InMemorySpanExporter):
    def increment(x: int) -> int:
        return x + 1

    def times_two(x: int) -> int:
        return x * 2

    chain = RunnableLambda(increment).with_config(run_name="add_one") | RunnableLambda(
        times_two
    ).with_config(run_name="double")

    assert chain.invoke(1) == 4

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    root = _span(spans, "RunnableSequence.workflow")
    add_one = _span(spans, "execute_task add_one")
    double = _span(spans, "execute_task double")
    assert root.parent is None
    assert _parent_id(add_one) == _span_id(root)
    assert _parent_id(double) == _span_id(root)
    # Bare values are not known-small state keys
    for span in (root, double):
        assert "lmnr.span.input" not in _attrs(span)
    assert "lmnr.span.output" not in _attrs(root)
    # LangChain's step tags are not the user's
    for span in spans:
        assert "lmnr.association.properties.tags" not in _attrs(span)
        assert "langchain.tags" not in _attrs(span)


def _glue_chain() -> Any:
    def shout(x: str) -> str:
        with Laminar.start_as_current_span("inside_lambda"):
            return x.upper()

    def to_messages(x: str) -> list[HumanMessage]:
        return [HumanMessage(content=x)]

    # A nested sequence of an anonymous lambda and a function-named lambda,
    # then an explicitly named lambda and a chat model
    inner = RunnableLambda(lambda x: x) | RunnableLambda(shout)
    return (
        inner
        | RunnableLambda(to_messages).with_config(run_name="convert")
        | _fake_chat_model(AIMessage(content="ok"))
    )


def _assert_glue_skipped(span_exporter: InMemorySpanExporter, roots: int = 1) -> None:
    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == sorted(
        [
            "RunnableSequence.workflow",
            "inside_lambda",
            "execute_task convert",
            "FakeMessagesListChatModel.chat",
        ]
        * roots
    )
    root_ids = {_span_id(span) for span in spans if span.name == "RunnableSequence.workflow"}
    assert all(span.parent is None for span in spans if _span_id(span) in root_ids)
    # Children of skipped runs parent to the nearest recorded ancestor
    for span in spans:
        if _span_id(span) not in root_ids:
            assert _parent_id(span) in root_ids


def test_glue_runs_are_skipped(span_exporter: InMemorySpanExporter):
    assert _glue_chain().invoke("hi").content == "ok"
    _assert_glue_skipped(span_exporter)


def test_glue_runs_are_skipped_stream(span_exporter: InMemorySpanExporter):
    _ = list(_glue_chain().stream("hi"))
    _assert_glue_skipped(span_exporter)


@pytest.mark.asyncio
async def test_glue_runs_are_skipped_async(span_exporter: InMemorySpanExporter):
    assert (await _glue_chain().ainvoke("hi")).content == "ok"
    _assert_glue_skipped(span_exporter)


@pytest.mark.asyncio
async def test_glue_runs_are_skipped_abatch(span_exporter: InMemorySpanExporter):
    # `abatch` starts the root runs under `asyncio.gather`, out of reach of
    # frame inspection; the default sequence name still identifies them
    _ = await _glue_chain().abatch(["a", "b"])
    _assert_glue_skipped(span_exporter, roots=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["invoke", "stream", "batch", "ainvoke"])
async def test_explicitly_named_lambdas_are_kept(span_exporter: InMemorySpanExporter, mode: str):
    def step(x: str) -> str:
        return x

    chain = (
        RunnableLambda(lambda x: x)
        | RunnableLambda(step, name="by_constructor")
        # Repeats the function's name, but is still set explicitly
        | RunnableLambda(step).with_config(run_name="step")
        | RunnableLambda(step)
    )
    if mode == "invoke":
        _ = chain.invoke("hi")
    elif mode == "stream":
        _ = list(chain.stream("hi"))
    elif mode == "batch":
        _ = chain.batch(["hi"])
    else:
        _ = await chain.ainvoke("hi")

    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == [
        "RunnableSequence.workflow",
        "execute_task by_constructor",
        "execute_task step",
    ]


def test_root_glue_run_is_kept(span_exporter: InMemorySpanExporter):
    def double(x: int) -> int:
        return x * 2

    assert RunnableLambda(double).invoke(1) == 2
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["double.workflow"]


def test_skipped_runs_are_cleared(span_exporter: InMemorySpanExporter):
    from lmnr.opentelemetry_lib.opentelemetry.instrumentation.langchain import (
        LangchainInstrumentor,
    )

    handler = LangchainInstrumentor()._handler
    assert handler is not None

    def fail(_: str) -> str:
        raise ValueError("boom")

    chain = RunnableLambda(lambda x: x) | (RunnableLambda(lambda x: x) | RunnableLambda(fail))
    with pytest.raises(ValueError, match="boom"):
        _ = chain.invoke("hi")
    _ = _glue_chain().invoke("hi")
    assert handler._runs == {}


def test_chain_error(span_exporter: InMemorySpanExporter):
    def fail(_: int) -> int:
        raise ValueError("boom")

    chain = RunnableLambda(fail).with_config(run_name="fail")
    with pytest.raises(ValueError, match="boom"):
        _ = chain.invoke(1)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "fail.workflow"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "boom"
    assert _attrs(span)["error.type"] == "ValueError"
    assert [event.name for event in span.events] == ["exception"]
    # The failed run's context does not leak into the caller
    assert context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is None
    assert Laminar.get_current_span() is None or not Laminar.get_current_span().is_recording()  # pyright: ignore[reportOptionalMemberAccess]


def _fake_chat_model(*responses: AIMessage) -> FakeMessagesListChatModel:
    return FakeMessagesListChatModel(responses=list(responses))


def _assert_chat_span(span: ReadableSpan) -> None:
    attrs = _attrs(span)
    assert span.name == "FakeMessagesListChatModel.chat"
    assert attrs["lmnr.span.type"] == "LLM"
    assert attrs["gen_ai.operation.name"] == "chat"
    # LangChain's own `ls_provider`, derived from the class name for models
    # that don't set one
    assert attrs["gen_ai.system"] == "fakemessageslistchatmodel"
    assert json.loads(cast(str, attrs["gen_ai.input.messages"])) == [
        {"role": "system", "parts": [{"type": "text", "content": "Be brief."}]},
        {"role": "user", "parts": [{"type": "text", "content": "What is 2+2?"}]},
    ]
    assert json.loads(cast(str, attrs["gen_ai.output.messages"])) == [
        {
            "role": "assistant",
            "parts": [
                {"type": "text", "content": "4"},
                {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "calculator",
                    "arguments": {"expression": "2+2"},
                },
            ],
            "finish_reason": "",
        }
    ]
    assert attrs["gen_ai.usage.input_tokens"] == 10
    assert attrs["gen_ai.usage.output_tokens"] == 3
    assert attrs["llm.usage.total_tokens"] == 13
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 2
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 4
    assert attrs["gen_ai.response.model"] == "fake-model-1"
    # The fake model has no request model, and the response's doesn't stand in
    assert "gen_ai.request.model" not in attrs
    assert attrs["gen_ai.response.id"] == "msg_1"


def _chat_response() -> AIMessage:
    return AIMessage(
        content="4",
        id="msg_1",
        tool_calls=[{"id": "call_1", "name": "calculator", "args": {"expression": "2+2"}}],
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 3,
            "total_tokens": 13,
            "input_token_details": {"cache_read": 4},
            "output_token_details": {"reasoning": 2},
        },
        response_metadata={"model_name": "fake-model-1"},
    )


CHAT_INPUT = [SystemMessage(content="Be brief."), HumanMessage(content="What is 2+2?")]


def test_chat_model(span_exporter: InMemorySpanExporter):
    model = _fake_chat_model(_chat_response())
    _ = model.invoke(CHAT_INPUT)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].parent is None
    _assert_chat_span(spans[0])
    assert context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is None


@pytest.mark.asyncio
async def test_chat_model_async(span_exporter: InMemorySpanExporter):
    model = _fake_chat_model(_chat_response())
    _ = await model.ainvoke(CHAT_INPUT)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_chat_span(spans[0])
    # `agenerate` ends the run from another task; the suppression it set
    # for the provider SDK must not keep suppressing the caller afterwards
    assert not context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)

    with Laminar.start_as_current_span("after"):
        pass
    assert len(span_exporter.get_finished_spans()) == 2


@pytest.mark.asyncio
async def test_chat_model_async_stream(span_exporter: InMemorySpanExporter):
    model = _fake_chat_model(AIMessage(content="four"))
    chunks = [chunk async for chunk in model.astream(CHAT_INPUT)]
    assert "".join(cast(str, chunk.content) for chunk in chunks) == "four"

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "FakeMessagesListChatModel.chat"
    output = json.loads(cast(str, _attrs(spans[0])["gen_ai.output.messages"]))
    assert output[0]["parts"] == [{"type": "text", "content": "four"}]
    assert not context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)

    with Laminar.start_as_current_span("after"):
        pass
    assert len(span_exporter.get_finished_spans()) == 2


def test_chat_model_suppresses_provider_instrumentation(span_exporter: InMemorySpanExporter):
    seen: list[tuple[object, bool]] = []

    class ProbeModel(FakeMessagesListChatModel):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            flag = context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)
            seen.append((flag, bool(flag)))
            return super()._generate(*args, **kwargs)

    _ = ProbeModel(responses=[AIMessage(content="ok")]).invoke("hi")

    assert len(seen) == 1
    flag, active_during_run = seen[0]
    assert active_during_run
    assert not flag  # off once the run has ended, wherever it is still attached
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["ProbeModel.chat"]


def test_runs_inside_llm_run_are_recorded(span_exporter: InMemorySpanExporter):
    suppressed_in_tool: list[bool] = []

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        suppressed_in_tool.append(bool(context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)))
        return query

    class ToolUsingModel(FakeMessagesListChatModel):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            _ = lookup.invoke({"query": "x"})
            return super()._generate(*args, **kwargs)

    _ = ToolUsingModel(responses=[AIMessage(content="ok")]).invoke("hi")

    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == ["ToolUsingModel.chat", "execute_tool lookup"]
    # The flag only silences the provider call of the LLM run itself, not
    # provider calls made by a tool running under it
    assert suppressed_in_tool == [False]


def test_runs_while_streaming_are_recorded(span_exporter: InMemorySpanExporter):
    echo = Tool(name="echo", func=lambda x: x, description="Echo.")
    model = GenericFakeChatModel(messages=iter([AIMessage(content="one two")]))

    for chunk in model.stream("hi"):
        # The LLM run is still open here, its flag attached in this context
        _ = echo.invoke(cast(str, chunk.content))

    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == [
        "GenericFakeChatModel.chat",
        "execute_tool echo",
        "execute_tool echo",
        "execute_tool echo",
    ]
    assert not context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)


def test_chat_model_error(span_exporter: InMemorySpanExporter):
    class FailingModel(FakeMessagesListChatModel):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("provider down")

    with pytest.raises(RuntimeError):
        _ = FailingModel(responses=[]).invoke("hi")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR
    assert _attrs(spans[0])["error.type"] == "RuntimeError"
    assert context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is None


@pytest.mark.parametrize(
    "run",
    [
        lambda: _fake_chat_model(_chat_response()).invoke(CHAT_INPUT),
        lambda: RunnableLambda(lambda x: x).invoke("hi"),
        lambda: Tool(name="echo", func=lambda x: x, description="Echo.").invoke("hi"),
        lambda: _StaticRetriever().invoke("cats"),
    ],
    ids=["llm", "chain", "tool", "retriever"],
)
def test_run_ends_when_recording_output_fails(
    span_exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, run: Any
):
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("cannot record")

    monkeypatch.setattr(callback_handler, "set_response_attributes", fail)
    monkeypatch.setattr(callback_handler.LaminarCallbackHandler, "_set_output", fail)
    _ = run()

    # The run still ends, and an LLM run's suppression with it
    assert len(span_exporter.get_finished_spans()) == 1
    assert not context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)
    with Laminar.start_as_current_span("after"):
        pass
    assert len(span_exporter.get_finished_spans()) == 2


def test_tool(span_exporter: InMemorySpanExporter):
    @tool
    def multiply(a: int, b: int) -> int:
        """Multiply two numbers."""
        with Laminar.start_as_current_span("inside_tool"):
            pass
        return a * b

    assert multiply.invoke({"a": 3, "b": 4}) == 12

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    tool_span = _span(spans, "execute_tool multiply")
    inner = _span(spans, "inside_tool")
    attrs = _attrs(tool_span)
    assert attrs["lmnr.span.type"] == "TOOL"
    assert attrs["gen_ai.operation.name"] == "execute_tool"
    assert attrs["gen_ai.tool.name"] == "multiply"
    assert attrs["gen_ai.tool.description"] == "Multiply two numbers."
    assert json.loads(cast(str, attrs["lmnr.span.input"])) == {"a": 3, "b": 4}
    assert json.loads(cast(str, attrs["lmnr.span.output"])) == 12
    # Spans opened inside the tool nest under it
    assert _parent_id(inner) == _span_id(tool_span)
    assert _attrs(inner)["lmnr.span.path"] == ("execute_tool multiply", "inside_tool")


def test_tool_call_id(span_exporter: InMemorySpanExporter):
    @tool
    def echo(text: str) -> str:
        """Echo the text."""
        return text

    _ = echo.invoke({"type": "tool_call", "id": "call_42", "name": "echo", "args": {"text": "x"}})

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert _attrs(spans[0])["gen_ai.tool.call.id"] == "call_42"


class _StaticRetriever(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [Document(page_content=f"about {query}", metadata={"source": "kb"})]


def test_retriever(span_exporter: InMemorySpanExporter):
    _ = _StaticRetriever().invoke("cats")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = _attrs(spans[0])
    assert spans[0].name == "vector_db_retrieve _StaticRetriever"
    assert attrs["gen_ai.operation.name"] == "vector_db_retrieve"
    assert json.loads(cast(str, attrs["lmnr.span.input"])) == "cats"
    assert json.loads(cast(str, attrs["lmnr.span.output"])) == [
        {"page_content": "about cats", "metadata": {"source": "kb"}}
    ]


def test_metadata_is_not_recorded_by_default(span_exporter: InMemorySpanExporter):
    chain = RunnableLambda(lambda x: x).with_config(run_name="echo", metadata={"user": "u1"})
    _ = chain.invoke("hi")

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert "langchain.metadata" not in _attrs(spans[0])


def test_metadata_is_sanitized(
    span_exporter: InMemorySpanExporter,
    instrument_options: Callable[[InstrumentOptions], None],
):
    instrument_options({"langchain": {"record_metadata": True}})

    class Secretive:
        def __str__(self) -> str:
            return "api_key=sk-secret"

    chain = RunnableLambda(lambda x: x).with_config(
        run_name="echo", metadata={"user": "u1", "client": Secretive(), "n": 1}
    )
    _ = chain.invoke("hi")

    spans = span_exporter.get_finished_spans()
    assert json.loads(cast(str, _attrs(spans[0])["langchain.metadata"])) == {"user": "u1", "n": 1}
    assert not any(key.startswith("lmnr.association.properties.") for key in _attrs(spans[0]))


def test_graph_is_not_recorded_when_disabled(
    span_exporter: InMemorySpanExporter,
    instrument_options: Callable[[InstrumentOptions], None],
):
    instrument_options({"langgraph": {"record_graph": False}})
    graph = _build_graph()
    _ = graph.invoke({"messages": [HumanMessage(content="hi")]})  # pyright: ignore[reportUnknownMemberType]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    for span in spans:
        assert NODES_KEY not in _attrs(span)
        assert EDGES_KEY not in _attrs(span)


@pytest.mark.asyncio
async def test_graph_is_not_recorded_when_disabled_async(
    span_exporter: InMemorySpanExporter,
    instrument_options: Callable[[InstrumentOptions], None],
):
    instrument_options({"langgraph": {"record_graph": False}})
    graph = _build_graph()
    _ = await graph.ainvoke({"messages": [HumanMessage(content="hi")]})  # pyright: ignore[reportUnknownMemberType]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    _ = _span(spans, "LangGraph.workflow")
    for span in spans:
        assert NODES_KEY not in _attrs(span)
        assert EDGES_KEY not in _attrs(span)


def test_graph_option_is_read_per_run(
    span_exporter: InMemorySpanExporter,
    instrument_options: Callable[[InstrumentOptions], None],
):
    # Instrumentors outlive initialize()/shutdown(), so the option must be read
    # on each run, not when the instrumentor was built
    graph = _build_graph()
    instrument_options({"langgraph": {"record_graph": False}})
    _ = graph.invoke({"messages": [HumanMessage(content="hi")]})  # pyright: ignore[reportUnknownMemberType]
    assert NODES_KEY not in _attrs(_span(span_exporter.get_finished_spans(), "LangGraph.workflow"))

    span_exporter.clear()
    instrument_options({})
    _ = graph.invoke({"messages": [HumanMessage(content="hi")]})  # pyright: ignore[reportUnknownMemberType]
    assert NODES_KEY in _attrs(_span(span_exporter.get_finished_spans(), "LangGraph.workflow"))


@pytest.mark.asyncio
@pytest.mark.parametrize("record_graph", [True, False])
async def test_async_stream_close_closes_the_graph(
    record_graph: bool, instrument_options: Callable[[InstrumentOptions], None]
):
    # Closing the wrapper must close the graph's iterator right away, with or
    # without the topology, not leave it to the async generator finalizer
    instrument_options({"langgraph": {"record_graph": record_graph}})
    closed: list[bool] = []

    async def graph_stream() -> AsyncIterator[int]:
        try:
            yield 1
            yield 2
        finally:
            closed.append(True)

    instance = SimpleNamespace(
        aget_graph=lambda: _as_awaitable(SimpleNamespace(nodes={}, edges=[]))
    )
    stream = async_wrap_pregel_stream(
        cast(Any, None), lambda *a, **kw: graph_stream(), instance, (), {}
    )
    assert await anext(stream) == 1
    await stream.aclose()
    assert closed == [True]


async def _as_awaitable(value: Any) -> Any:
    return value


SESSION_KEY = "lmnr.association.properties.session_id"


def test_thread_id_is_the_session(span_exporter: InMemorySpanExporter):
    # A LangGraph thread is a conversation: each invocation is a trace, and
    # LangSmith groups them into a thread, as the LangSmith bridge does
    graph = _build_graph()
    for _ in range(2):
        _ = graph.invoke(  # pyright: ignore[reportUnknownMemberType]
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "thread-1"}},
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6
    assert len({cast(Any, span.context).trace_id for span in spans}) == 2
    assert {_attrs(span).get(SESSION_KEY) for span in spans} == {"thread-1"}
    assert _attrs(_span(spans, "LangGraph.workflow"))["gen_ai.conversation.id"] == "thread-1"


@pytest.mark.parametrize("key", ["session_id", "thread_id", "conversation_id"])
def test_langsmith_thread_metadata_is_the_session(span_exporter: InMemorySpanExporter, key: str):
    @observe(name="inner")
    def inner(x: str) -> str:
        return x

    chain = RunnableLambda(inner, name="step") | RunnableLambda(lambda x: x, name="other")
    _ = chain.invoke("hi", config={"metadata": {key: "thread-1"}})

    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == [
        "RunnableSequence.workflow",
        "execute_task other",
        "execute_task step",
        "inner",
    ]
    # Spans under the run join the session too, not only LangChain's
    assert {_attrs(span).get(SESSION_KEY) for span in spans} == {"thread-1"}


def test_langsmith_thread_keys_are_read_in_order(span_exporter: InMemorySpanExporter):
    chain = RunnableLambda(lambda x: x, name="step")
    _ = chain.invoke(
        "hi",
        config={"metadata": {"conversation_id": "c", "thread_id": "t", "session_id": "s"}},
    )

    assert _attrs(span_exporter.get_finished_spans()[0])[SESSION_KEY] == "s"


def test_nested_glue_run_thread_is_the_session(span_exporter: InMemorySpanExporter):
    # A skipped glue run that brings its own thread still puts it on the
    # context code in its body runs under (Bugbot, PR #466)
    @observe(name="inner")
    def inner(x: str) -> str:
        return x

    def outer(x: str, config: RunnableConfig) -> str:
        glue = RunnableLambda[str, str](lambda y: inner(y))
        return glue.invoke(x, config={**config, "metadata": {"thread_id": "thread-1"}})

    _ = RunnableLambda(outer, name="outer").invoke("hi")

    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == ["inner", "outer.workflow"]
    assert _attrs(_span(spans, "inner"))[SESSION_KEY] == "thread-1"
    assert SESSION_KEY not in _attrs(_span(spans, "outer.workflow"))


def test_outer_session_wins_over_thread_id(span_exporter: InMemorySpanExporter):
    graph = _build_graph()

    @observe(name="outer", session_id="outer-session")
    def run() -> None:
        _ = graph.invoke(  # pyright: ignore[reportUnknownMemberType]
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "thread-1"}},
        )

    run()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4
    assert {_attrs(span).get(SESSION_KEY) for span in spans} == {"outer-session"}
    # The thread id is still recorded on the graph's own span
    assert _attrs(_span(spans, "LangGraph.workflow"))["gen_ai.conversation.id"] == "thread-1"


def test_no_thread_no_session(span_exporter: InMemorySpanExporter):
    _ = _build_graph().invoke({"messages": [HumanMessage(content="hi")]})  # pyright: ignore[reportUnknownMemberType]

    assert all(SESSION_KEY not in _attrs(span) for span in span_exporter.get_finished_spans())


USER_KEY = "lmnr.association.properties.user_id"
TAGS_KEY = "lmnr.association.properties.tags"


def test_user_id_metadata_is_the_user(span_exporter: InMemorySpanExporter):
    # As LangSmith and the LangSmith bridge read it
    @observe(name="inner")
    def inner(x: str) -> str:
        return x

    chain = RunnableLambda(inner, name="step") | RunnableLambda(lambda x: x, name="other")
    _ = chain.invoke("hi", config={"metadata": {"user_id": "user-7"}})

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4
    assert {_attrs(span).get(USER_KEY) for span in spans} == {"user-7"}


def test_outer_user_wins_over_user_id(span_exporter: InMemorySpanExporter):
    @observe(name="outer", user_id="outer-user")
    def run() -> None:
        _ = RunnableLambda(lambda x: x, name="step").invoke(
            "hi", config={"metadata": {"user_id": "user-7"}}
        )

    run()

    spans = span_exporter.get_finished_spans()
    assert {_attrs(span).get(USER_KEY) for span in spans} == {"outer-user"}


def test_run_tags_are_trace_tags(span_exporter: InMemorySpanExporter):
    chain = RunnableLambda(lambda x: x, name="step") | RunnableLambda(lambda x: x, name="other")
    _ = chain.invoke("hi", config={"tags": ["t1", "t1", "langsmith:nostream"]})

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    # Without LangChain's `seq:step:N` and LangSmith's markers, deduplicated
    for span in spans:
        assert _attrs(span)[TAGS_KEY] == ("t1",)
        assert "langchain.tags" not in _attrs(span)


def _provider_chat_model(ls_params: dict[str, Any]) -> FakeMessagesListChatModel:
    class ProviderChatModel(FakeMessagesListChatModel):
        @override
        def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
            return ls_params

    return ProviderChatModel(responses=[AIMessage(content="ok")])


@pytest.mark.parametrize(
    ("ls_provider", "system"),
    [("openai", "openai"), ("amazon_bedrock", "bedrock"), ("google_genai", "gemini")],
)
def test_llm_provider_is_langchains_ls_provider(
    span_exporter: InMemorySpanExporter, ls_provider: str, system: str
):
    # The provider names in Laminar's model prices, as the LangSmith bridge
    # records them; not the model class (`aws.bedrock` would price as `aws`)
    _ = _provider_chat_model({"ls_provider": ls_provider}).invoke("hi")

    [span] = span_exporter.get_finished_spans()
    assert _attrs(span)["gen_ai.system"] == system
    assert _attrs(span)["gen_ai.provider.name"] == system


def test_llm_provider_falls_back_to_the_model_class(span_exporter: InMemorySpanExporter):
    _ = _provider_chat_model({}).invoke("hi")

    [span] = span_exporter.get_finished_spans()
    assert _attrs(span)["gen_ai.system"] == "langchain"


def test_hidden_runs_are_skipped_when_nested(span_exporter: InMemorySpanExporter):
    # LangSmith hides runs tagged `langsmith:hidden` (LangGraph's `__start__`),
    # and so does the LangSmith bridge
    @observe(name="inner")
    def inner(x: str) -> str:
        return x

    hidden = RunnableLambda(inner, name="hidden_step").with_config(tags=["langsmith:hidden"])
    chain = RunnableLambda(lambda x: x, name="step") | hidden
    _ = chain.invoke("hi")

    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == [
        "RunnableSequence.workflow",
        "execute_task step",
        "inner",
    ]
    assert _parent_id(_span(spans, "inner")) == _span_id(_span(spans, "RunnableSequence.workflow"))

    # A root one is kept, like a root glue run
    span_exporter.clear()
    _ = hidden.invoke("hi")
    assert sorted(span.name for span in span_exporter.get_finished_spans()) == [
        "hidden_step.workflow",
        "inner",
    ]


OPENAI_MODEL = "gpt-6-luna"


def _chat_openai(**kwargs: Any) -> ChatOpenAI:
    # Replays VCR cassettes; the key is only real when re-recording
    return ChatOpenAI(
        model=OPENAI_MODEL,
        api_key=SecretStr(os.getenv("OPENAI_API_KEY", "test-api-key")),
        # langchain-openai shares its default async client across tests, which breaks
        # once the event loop that created it is closed
        http_client=httpx.Client(),
        http_async_client=httpx.AsyncClient(),
        **kwargs,
    )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """Live requests to OpenAI chat completions (a cassette only holds the recorded ones).

    Selected by path, not by counting all httpx traffic, which is a latent flake.
    """
    requests: list[httpx.Request] = []
    send = httpx.Client.send
    asend = httpx.AsyncClient.send

    def _record(request: httpx.Request) -> None:
        if request.url.path.endswith("/chat/completions"):
            requests.append(request)

    def spy_send(self: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        _record(request)
        return send(self, request, **kwargs)

    async def spy_asend(
        self: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        _record(request)
        return await asend(self, request, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", spy_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", spy_asend)
    return requests


def _assert_traceparent(sent: list[httpx.Request], span: ReadableSpan) -> None:
    assert span.context is not None
    assert len(sent) == 1
    assert (
        sent[0]
        .headers["traceparent"]
        .startswith(f"00-{span.context.trace_id:032x}-{span.context.span_id:016x}-")
    )


def _assert_openai_spans(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request], streamed: bool = False
):
    spans = span_exporter.get_finished_spans()
    # The OpenAI SDK instrumentation records the call; LangChain opens no
    # span of its own for it
    assert [span.name for span in spans] == ["openai.chat"]
    span = spans[0]
    attrs = _attrs(span)
    assert attrs["lmnr.span.type"] == "LLM"
    assert attrs["lmnr.span.instrumentation_scope.name"] == "openai"
    assert attrs["gen_ai.request.model"] == OPENAI_MODEL
    assert cast(str, attrs["gen_ai.response.model"]).startswith(OPENAI_MODEL)
    assert attrs["gen_ai.response.id"]
    assert cast(int, attrs["gen_ai.usage.input_tokens"]) > 0
    assert cast(int, attrs["gen_ai.usage.output_tokens"]) > 0
    assert span.parent is None
    _assert_traceparent(sent, span)
    assert not context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)


@pytest.mark.vcr
def test_openai_handed_off_to_provider(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    _ = _chat_openai().invoke("What is the capital of France?")
    _assert_openai_spans(span_exporter, sent)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_handed_off_to_provider_async(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    _ = await _chat_openai().ainvoke("What is the capital of France?")
    _assert_openai_spans(span_exporter, sent)


@pytest.mark.vcr
def test_openai_handed_off_to_provider_stream(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    model = _chat_openai(stream_usage=True)
    chunks = list(model.stream("What is the capital of France?"))
    assert "Paris" in "".join(cast(str, chunk.content) for chunk in chunks)
    _assert_openai_spans(span_exporter, sent, streamed=True)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_handed_off_to_provider_async_stream(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    model = _chat_openai(stream_usage=True)
    chunks = [chunk async for chunk in model.astream("What is the capital of France?")]
    assert "Paris" in "".join(cast(str, chunk.content) for chunk in chunks)
    _assert_openai_spans(span_exporter, sent, streamed=True)


@pytest.mark.vcr
def test_openai_handed_off_span_nests_under_chain(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    chain = RunnableLambda(lambda x: x) | _chat_openai()
    _ = chain.invoke("What is the capital of France?")

    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == [
        "RunnableSequence.workflow",
        "openai.chat",
    ]
    assert _parent_id(_span(spans, "openai.chat")) == _span_id(
        _span(spans, "RunnableSequence.workflow")
    )


@pytest.mark.vcr("test_openai_handed_off_span_nests_under_chain.yaml")
def test_openai_handed_off_span_joins_the_thread(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    chain = RunnableLambda(lambda x: x) | _chat_openai()
    _ = chain.invoke(
        "What is the capital of France?", config={"metadata": {"thread_id": "thread-1"}}
    )

    spans = span_exporter.get_finished_spans()
    assert {span.name: _attrs(span).get(SESSION_KEY) for span in spans} == {
        "RunnableSequence.workflow": "thread-1",
        "openai.chat": "thread-1",
    }


def test_openai_handed_off_error_clears_run(span_exporter: InMemorySpanExporter):
    from lmnr.opentelemetry_lib.opentelemetry.instrumentation.langchain import (
        LangchainInstrumentor,
    )

    handler = LangchainInstrumentor()._handler
    assert handler is not None
    transport = httpx.MockTransport(
        lambda _: httpx.Response(500, json={"error": {"message": "boom"}})
    )
    model = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=SecretStr("test-api-key"),
        http_client=httpx.Client(transport=transport),
        max_retries=0,
    )
    with pytest.raises(Exception, match="boom"):
        _ = model.invoke("What is the capital of France?")

    # `on_llm_error` (no `on_llm_end`) and no parent run to clean up after it
    assert handler._handed_off == {}
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["openai.chat"]
    assert spans[0].status.status_code == StatusCode.ERROR


@pytest.fixture
def openai_uninstrumented(monkeypatch: pytest.MonkeyPatch) -> None:
    from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai import OpenAIInstrumentor

    monkeypatch.setattr(OpenAIInstrumentor(), "_is_instrumented_by_opentelemetry", False)


def _assert_langchain_openai_span(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request], streamed: bool = False
):
    spans = span_exporter.get_finished_spans()
    # The OpenAI SDK instrumentation underneath is suppressed
    assert [span.name for span in spans] == ["ChatOpenAI.chat"]
    span = spans[0]
    attrs = _attrs(span)
    assert attrs["lmnr.span.instrumentation_scope.name"] == "langchain"
    assert attrs["gen_ai.system"] == "openai"
    assert attrs["gen_ai.request.model"] == OPENAI_MODEL
    assert cast(str, attrs["gen_ai.response.model"]).startswith(OPENAI_MODEL)
    if not streamed:
        # Merged stream chunks carry LangChain's own `lc_run--` message id
        assert attrs["gen_ai.response.id"]
    assert cast(int, attrs["gen_ai.usage.input_tokens"]) > 0
    assert cast(int, attrs["gen_ai.usage.output_tokens"]) > 0
    assert attrs["gen_ai.response.finish_reasons"] == ("stop",)
    _assert_traceparent(sent, span)
    assert not context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY)


@pytest.mark.vcr
@pytest.mark.usefixtures("openai_uninstrumented")
def test_openai_traceparent_header(span_exporter: InMemorySpanExporter, sent: list[httpx.Request]):
    _ = _chat_openai().invoke("What is the capital of France?")
    _assert_langchain_openai_span(span_exporter, sent)


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_uninstrumented")
async def test_openai_traceparent_header_async(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    _ = await _chat_openai().ainvoke("What is the capital of France?")
    _assert_langchain_openai_span(span_exporter, sent)


@pytest.mark.vcr
@pytest.mark.usefixtures("openai_uninstrumented")
def test_openai_traceparent_header_stream(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    model = _chat_openai(stream_usage=True)
    # `stream` calls `_stream` without a `run_manager`
    chunks = list(model.stream("What is the capital of France?"))
    assert "Paris" in "".join(cast(str, chunk.content) for chunk in chunks)
    _assert_langchain_openai_span(span_exporter, sent, streamed=True)


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_uninstrumented")
async def test_openai_traceparent_header_async_stream(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    model = _chat_openai(stream_usage=True)
    chunks = [chunk async for chunk in model.astream("What is the capital of France?")]
    assert "Paris" in "".join(cast(str, chunk.content) for chunk in chunks)
    _assert_langchain_openai_span(span_exporter, sent, streamed=True)


@pytest.mark.vcr
def test_openai_inside_llm_run_keeps_langchain_span(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    inner = _chat_openai()

    class DelegatingModel(FakeMessagesListChatModel):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            _ = inner.invoke("What is the capital of France?")
            return super()._generate(*args, **kwargs)

    _ = DelegatingModel(responses=[AIMessage(content="ok")]).invoke("hi")

    # The outer LLM run suppresses the provider instrumentation, so the inner
    # run cannot be handed off to it
    spans = span_exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == ["ChatOpenAI.chat", "DelegatingModel.chat"]


class _City(TypedDict):
    city: str


@pytest.mark.vcr
def test_openai_structured_output_keeps_langchain_span(
    span_exporter: InMemorySpanExporter, sent: list[httpx.Request]
):
    model = _chat_openai().with_structured_output(_City, method="json_schema")
    assert cast(dict[str, Any], model.invoke("What is the capital of France?"))["city"] == "Paris"

    # It may go through `responses.parse`, which the OpenAI instrumentation
    # does not record, so the LangChain span stays
    spans = span_exporter.get_finished_spans()
    assert "ChatOpenAI.chat" in [span.name for span in spans]
    assert "openai.chat" not in [span.name for span in spans]


def test_agent_loop_with_tools(span_exporter: InMemorySpanExporter):
    responses: Iterator[AIMessage] = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_1", "name": "get_current_weather", "args": {"__arg1": "Tokyo"}}
                ],
            ),
            AIMessage(content="It is sunny in Tokyo."),
        ]
    )
    model = _fake_chat_model(*responses)

    def call_model(state: AgentState) -> AgentState:
        return {"messages": [model.invoke(state["messages"])]}

    builder = StateGraph(AgentState)
    _ = builder.add_node("assistant", call_model)  # pyright: ignore[reportUnknownMemberType]
    _ = builder.add_node("tools", ToolNode(tools))  # pyright: ignore[reportUnknownMemberType]
    _ = builder.add_edge(START, "assistant")
    _ = builder.add_conditional_edges("assistant", tools_condition)
    _ = builder.add_edge("tools", "assistant")
    graph = builder.compile()  # pyright: ignore[reportUnknownMemberType]

    _ = graph.invoke({"messages": [HumanMessage(content="Weather in Tokyo?")]})  # pyright: ignore[reportUnknownMemberType]

    spans = span_exporter.get_finished_spans()
    root = _span(spans, "LangGraph.workflow")
    by_id = {_span_id(span): span for span in spans}
    llm_spans = [span for span in spans if span.name == "FakeMessagesListChatModel.chat"]
    tool_span = _span(spans, "execute_tool get_current_weather")
    assert len(llm_spans) == 2
    assert _attrs(tool_span)["gen_ai.tool.call.id"] == "call_1"
    assert json.loads(cast(str, _attrs(tool_span)["lmnr.span.output"]))["content"] == (
        "The weather in Tokyo is sunny."
    )
    # Everything hangs off the one graph root
    assert [span for span in spans if span.parent is None] == [root]
    for span in [*llm_spans, tool_span]:
        ancestor = span
        while ancestor.parent is not None:
            ancestor = by_id[ancestor.parent.span_id]
        assert ancestor is root
    assert context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is None


def test_thread_id_is_conversation_id(span_exporter: InMemorySpanExporter):
    graph = _build_graph()
    _ = graph.invoke(  # pyright: ignore[reportUnknownMemberType]
        {"messages": [HumanMessage(content="hi")]},
        config={"configurable": {"thread_id": "thread-1"}},
    )

    workflow_span = _span(span_exporter.get_finished_spans(), "LangGraph.workflow")
    assert _attrs(workflow_span)["gen_ai.conversation.id"] == "thread-1"
