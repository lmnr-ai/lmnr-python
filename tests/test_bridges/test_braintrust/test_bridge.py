"""The Braintrust bridge against the real Braintrust SDK and a local fake
Braintrust API (`conftest.FakeBraintrust`)."""

from __future__ import annotations

import json
import threading
import uuid
from typing import Any, cast

import braintrust
import pytest
from braintrust.logger import _HTTPBackgroundLogger
from braintrust.span_types import SpanTypeAttribute

from lmnr.opentelemetry_lib.bridges.braintrust import BraintrustBridge
from lmnr.opentelemetry_lib.bridges.braintrust import spans as spans_module
from lmnr.opentelemetry_lib.bridges.braintrust.spans import BraintrustSpanRecorder
from lmnr.opentelemetry_lib.tracing.attributes import (
    ASSOCIATION_PROPERTIES,
    SPAN_BRIDGE_NAME,
    SPAN_BRIDGE_VERSION,
    SPAN_IDS_PATH,
    SPAN_PATH,
)
from lmnr.opentelemetry_lib.utils.package_check import get_package_version
from lmnr.sdk.decorators import observe
from lmnr.sdk.laminar import Laminar as LaminarSDK

from .conftest import FakeBraintrust, Laminar, attrs, ids, new_logger, parent_id


@pytest.fixture(autouse=True)
def _slow_background_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the tests' explicit flushes upload, so batches are the same in
    # every run.
    monkeypatch.setenv("BRAINTRUST_FLUSH_DELAY_MS", "600000")
    monkeypatch.delenv("BRAINTRUST_OTEL_COMPAT", raising=False)


def _scenario(logger: Any) -> None:
    @braintrust.traced(type=SpanTypeAttribute.TOOL)
    def lookup(q: str) -> list[str]:
        return [q]

    @braintrust.traced
    def fail() -> None:
        raise ValueError("kaboom")

    @braintrust.traced(name="agent")
    def agent(q: str) -> str:
        braintrust.current_span().log(
            metadata={"session_id": "s-1", "user_id": "u-1", "env": "test"}, tags=["t1"]
        )
        _ = lookup(q)
        try:
            fail()
        except ValueError:
            pass
        with braintrust.start_span(name="llm", type=SpanTypeAttribute.LLM) as span:
            span.log(
                input=[{"role": "user", "content": q}],
                output=[{"role": "assistant", "content": "hi"}],
                metadata={"model": "gpt-4o", "provider": "openai", "temperature": 0.2},
                metrics={"prompt_tokens": 3, "completion_tokens": 2, "tokens": 5},
            )
        return "done"

    _ = agent("hello")
    logger.flush()


def _normalized(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows with ids, times and the process-wide span counter replaced, so
    two runs of the same code compare equal."""
    rows = sorted(
        rows,
        key=lambda r: (
            str(r.get("span_attributes", {}).get("name")),
            str(r.get("span_attributes", {}).get("type")),
        ),
    )
    names: dict[str, str] = {}

    def name_of(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return names.setdefault(value, f"id-{len(names)}")

    out: list[dict[str, Any]] = []
    for row in rows:
        row = json.loads(json.dumps(row))
        for key in ("id", "span_id", "root_span_id"):
            if key in row:
                row[key] = name_of(row[key])
        if isinstance(row.get("span_parents"), list):
            row["span_parents"] = [name_of(p) for p in row["span_parents"]]
        for key in ("start", "end"):
            if key in row.get("metrics", {}):
                row["metrics"][key] = 0
        row.pop("created", None)
        row.get("span_attributes", {}).pop("exec_counter", None)
        row.get("context", {}).pop("caller_lineno", None)
        out.append(row)
    return out


def _traffic(fake: FakeBraintrust) -> list[tuple[str, str]]:
    # Braintrust posts a flush's batches in parallel, in any order.
    return sorted((method, path) for method, path, _ in fake.uploads())


@pytest.mark.parametrize("max_bytes", [None, 300], ids=["direct", "overflow"])
def test_braintrust_traffic_is_unchanged_by_the_bridge(
    laminar: Laminar, max_bytes: int | None
) -> None:
    without = FakeBraintrust(logs3_payload_max_bytes=max_bytes)
    with_bridge = FakeBraintrust(logs3_payload_max_bytes=max_bytes)
    try:
        _scenario(new_logger(without))
        bridge = BraintrustBridge()
        assert bridge.install(laminar.context)
        try:
            _scenario(new_logger(with_bridge))
        finally:
            bridge.uninstall()

        assert _traffic(with_bridge) == _traffic(without)
        assert _normalized(with_bridge.rows()) == _normalized(without.rows())
        if max_bytes is not None:
            # Rows went through `/logs3/overflow` and the object store, not
            # in the `/logs3` body; Laminar still got every span.
            assert ("POST", "/logs3/overflow") in _traffic(with_bridge)
        assert sorted(s.name for s in laminar.spans()) == ["agent", "fail", "llm", "lookup"]
    finally:
        without.close()
        with_bridge.close()


def test_records_braintrust_spans(
    laminar: Laminar, bridge: BraintrustBridge, bt_logger: Any, fake_braintrust: FakeBraintrust
) -> None:
    _scenario(bt_logger)

    agent, lookup, fail, llm = (laminar.span(n) for n in ("agent", "lookup", "fail", "llm"))
    rows = {r["span_attributes"]["name"]: r for r in fake_braintrust.rows()}
    # Laminar's ids are Braintrust's.
    assert ids(agent).span_id == int(rows["agent"]["span_id"], 16)
    assert ids(agent).trace_id == int(rows["agent"]["root_span_id"], 16)
    assert agent.parent is None
    for child in (lookup, fail, llm):
        assert parent_id(child) == ids(agent).span_id
        assert ids(child).trace_id == ids(agent).trace_id
    assert attrs(llm)[SPAN_PATH] == ("agent", "llm")

    assert attrs(agent)["lmnr.span.type"] == "DEFAULT"
    assert attrs(lookup)["lmnr.span.type"] == "TOOL"
    assert attrs(lookup)["gen_ai.tool.name"] == "lookup"
    assert json.loads(attrs(lookup)["lmnr.span.input"]) == {"q": "hello"}
    assert json.loads(attrs(lookup)["lmnr.span.output"]) == ["hello"]

    llm_attrs = attrs(llm)
    assert llm_attrs["lmnr.span.type"] == "LLM"
    assert json.loads(llm_attrs["gen_ai.input.messages"]) == [{"role": "user", "content": "hello"}]
    assert json.loads(llm_attrs["gen_ai.output.messages"]) == [
        {"role": "assistant", "content": "hi"}
    ]
    assert llm_attrs["gen_ai.request.model"] == "gpt-4o"
    assert llm_attrs["gen_ai.system"] == "openai"
    assert llm_attrs["gen_ai.request.temperature"] == 0.2
    assert llm_attrs["gen_ai.usage.input_tokens"] == 3
    assert llm_attrs["gen_ai.usage.output_tokens"] == 2
    assert llm_attrs["llm.usage.total_tokens"] == 5

    agent_attrs = attrs(agent)
    assert agent_attrs[f"{ASSOCIATION_PROPERTIES}.session_id"] == "s-1"
    assert agent_attrs[f"{ASSOCIATION_PROPERTIES}.user_id"] == "u-1"
    assert agent_attrs[f"{ASSOCIATION_PROPERTIES}.tags"] == ("t1",)
    assert agent_attrs[f"{ASSOCIATION_PROPERTIES}.metadata.env"] == "test"
    assert agent_attrs[SPAN_BRIDGE_NAME] == "braintrust"
    assert agent_attrs[SPAN_BRIDGE_VERSION] == get_package_version("braintrust")

    assert [e.name for e in fail.events] == ["exception"]
    event = dict(fail.events[0].attributes or {})
    assert event["exception.type"] == "ValueError"
    assert event["exception.message"] == "kaboom"
    assert "Traceback" in str(event["exception.stacktrace"])
    # Braintrust's times.
    assert agent.start_time is not None and llm.start_time is not None
    assert agent.start_time <= llm.start_time


def test_nests_under_the_active_laminar_span(
    laminar: Laminar, bridge: BraintrustBridge, bt_logger: Any
) -> None:
    with LaminarSDK.start_as_current_span("outer") as outer:
        LaminarSDK.set_trace_session_id("laminar-session")
        _scenario(bt_logger)
        outer_ids = ids(outer)
        outer_path = tuple(cast(list[str], dict(outer.attributes or {})[SPAN_PATH]))

    agent, llm = laminar.span("agent"), laminar.span("llm")
    assert parent_id(agent) == outer_ids.span_id
    assert ids(agent).trace_id == outer_ids.trace_id
    assert ids(llm).trace_id == outer_ids.trace_id
    assert parent_id(llm) == ids(agent).span_id
    assert attrs(llm)[SPAN_PATH] == (*outer_path, "agent", "llm")
    assert attrs(llm)[SPAN_IDS_PATH][-2:] == tuple(
        str(uuid.UUID(int=ids(s).span_id)) for s in (agent, llm)
    )
    # Laminar's own session wins over the span's metadata.
    assert attrs(agent)[f"{ASSOCIATION_PROPERTIES}.session_id"] == "laminar-session"


def test_compat_mode_crashes_inside_laminar_spans_without_the_bridge(
    fake_braintrust: FakeBraintrust, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Why the tap wraps Braintrust's OTel `get_current_span_info`: it takes a
    `LaminarSpan` (it has a `span_id()` method) for a Braintrust span."""
    monkeypatch.setenv("BRAINTRUST_OTEL_COMPAT", "true")
    logger = new_logger(fake_braintrust)

    @observe(name="outer")
    def outer() -> None:
        _scenario(logger)

    with pytest.raises(AttributeError, match="start_span"):
        outer()


def test_compat_mode_nests_under_laminar_spans(
    laminar: Laminar,
    bridge: BraintrustBridge,
    fake_braintrust: FakeBraintrust,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BRAINTRUST_OTEL_COMPAT", "true")
    logger = new_logger(fake_braintrust)
    seen: list[Any] = []

    # `@observe` puts a `LaminarSpan` in the global OTel context, which
    # Braintrust's compat mode reads.
    @observe(name="outer")
    def outer() -> None:
        seen.append(LaminarSDK.get_current_span())
        _scenario(logger)

    outer()
    outer_ids = ids(seen[0])
    outer_path = tuple(cast(list[str], dict(seen[0].attributes or {})[SPAN_PATH]))

    # Braintrust itself took the Laminar span as the parent ...
    rows = {r["span_attributes"]["name"]: r for r in fake_braintrust.rows()}
    assert rows["agent"]["root_span_id"] == format(outer_ids.trace_id, "032x")
    assert rows["agent"]["span_parents"] == [format(outer_ids.span_id, "016x")]
    # ... and the bridge links it once, with the Laminar path.
    agent, llm = laminar.span("agent"), laminar.span("llm")
    assert parent_id(agent) == outer_ids.span_id
    assert ids(agent).trace_id == outer_ids.trace_id
    assert attrs(agent)[SPAN_PATH] == (*outer_path, "agent")
    assert attrs(llm)[SPAN_PATH] == (*outer_path, "agent", "llm")
    assert parent_id(llm) == ids(agent).span_id


def test_masked_values_reach_laminar(
    laminar: Laminar, bridge: BraintrustBridge, bt_logger: Any
) -> None:
    def mask(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: mask(v) for k, v in cast(dict[str, Any], value).items()}
        if isinstance(value, list):
            return [mask(v) for v in cast(list[Any], value)]
        return "***" if value == "hello" else value

    braintrust.set_masking_function(mask)
    try:
        _scenario(bt_logger)
    finally:
        braintrust.set_masking_function(None)
    lookup = attrs(laminar.span("lookup"))
    assert json.loads(lookup["lmnr.span.input"]) == {"q": "***"}
    assert json.loads(lookup["lmnr.span.output"]) == ["***"]
    llm = attrs(laminar.span("llm"))
    assert json.loads(llm["gen_ai.input.messages"]) == [{"role": "user", "content": "***"}]


def test_a_span_flushed_in_parts_is_one_span(
    laminar: Laminar, bridge: BraintrustBridge, bt_logger: Any, fake_braintrust: FakeBraintrust
) -> None:
    span = bt_logger.start_span(name="long", input="question")
    bt_logger.flush()
    assert laminar.spans() == []
    span.log(output="answer", metadata={"step": 2})
    span.end()
    bt_logger.flush()

    long = attrs(laminar.span("long"))
    assert json.loads(long["lmnr.span.input"]) == "question"
    assert json.loads(long["lmnr.span.output"]) == "answer"
    assert long[f"{ASSOCIATION_PROPERTIES}.metadata.step"] == 2
    assert len([r for r in fake_braintrust.rows() if r.get("span_id")]) == 2


def test_late_scores_and_feedback_add_no_span(
    laminar: Laminar, bridge: BraintrustBridge, bt_logger: Any
) -> None:
    span = bt_logger.start_span(name="answer", input="q")
    span.log(output="a")
    span.end()
    bt_logger.flush()
    bt_logger.log_feedback(id=span.id, scores={"correct": 1}, comment="good")
    bt_logger.flush()
    assert [s.name for s in laminar.spans()] == ["answer"]


def test_experiments_are_not_recorded(
    laminar: Laminar, bridge: BraintrustBridge, fake_braintrust: FakeBraintrust
) -> None:
    _ = new_logger(fake_braintrust)
    experiment = braintrust.init(
        project="p", experiment="e", api_key="sk-test", app_url=fake_braintrust.url
    )
    with experiment.start_span(name="eval-task", input={"q": 1}) as span:
        span.log(output=2, scores={"exact": 1})
    experiment.flush()
    assert [r.get("experiment_id") for r in fake_braintrust.rows()] == [
        "22222222-2222-2222-2222-222222222222"
    ]
    assert laminar.spans() == []


def test_open_spans_are_recorded_as_incomplete_at_shutdown(
    laminar: Laminar, bt_logger: Any
) -> None:
    bridge = BraintrustBridge()
    assert bridge.install(laminar.context)
    try:
        span = bt_logger.start_span(name="unfinished", input="q")
        bt_logger.flush()
    finally:
        bridge.uninstall()
    unfinished = attrs(laminar.span("unfinished"))
    assert unfinished["braintrust.span.incomplete"] is True
    assert json.loads(unfinished["lmnr.span.input"]) == "q"
    span.end()


def test_shutdown_flushes_braintrusts_queued_rows(
    laminar: Laminar, bt_logger: Any, fake_braintrust: FakeBraintrust
) -> None:
    bridge = BraintrustBridge()
    assert bridge.install(laminar.context)
    try:
        bt_logger.start_span(name="queued", input="q").end()
        # Still in Braintrust's queue (`BRAINTRUST_FLUSH_DELAY_MS` is raised).
        assert laminar.spans() == []
    finally:
        bridge.uninstall()
    assert "braintrust.span.incomplete" not in attrs(laminar.span("queued"))
    assert [r["span_attributes"]["name"] for r in fake_braintrust.rows()] == ["queued"]


def test_shutdown_during_a_flush_records_a_span_once(
    laminar: Laminar, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = BraintrustSpanRecorder(laminar.processor, laminar.provider, bridge_version=None)
    row = {
        "span_id": "a" * 16,
        "root_span_id": "b" * 32,
        "log_id": "g",
        "project_id": "p",
        "span_attributes": {"name": "flushed", "type": "task"},
        "metrics": {"start": 1.0, "end": 2.0},
    }
    # Hold the flush thread inside the merge of the span's only row.
    merging, release = threading.Event(), threading.Event()
    merge_row = spans_module.merge_row

    def slow_merge(into: dict[str, Any], partial: Any) -> None:
        merging.set()
        _ = release.wait(5)
        merge_row(into, partial)

    monkeypatch.setattr(spans_module, "merge_row", slow_merge)
    flush = threading.Thread(target=recorder.on_rows, args=([row],))
    flush.start()
    assert merging.wait(5)
    shutdown = threading.Thread(target=recorder.end_open_spans)
    shutdown.start()
    shutdown.join(0.2)
    release.set()
    flush.join(5)
    shutdown.join(5)
    (span,) = laminar.spans()
    assert "braintrust.span.incomplete" not in attrs(span)


def _row(span_id: str, **fields: Any) -> dict[str, Any]:
    return {
        "span_id": span_id,
        "root_span_id": "b" * 32,
        "log_id": "g",
        "project_id": "p",
        **fields,
    }


def test_rows_after_close_are_ignored(laminar: Laminar) -> None:
    recorder = BraintrustSpanRecorder(laminar.processor, laminar.provider, bridge_version=None)
    recorder.on_rows([_row("a" * 16, span_attributes={"name": "open"}, metrics={"start": 1.0})])
    assert recorder.close() == 1
    # A flush on Braintrust's thread between `close()` and the tap's removal.
    recorder.on_rows(
        [
            _row("a" * 16, metrics={"end": 2.0}),
            _row("c" * 16, span_attributes={"name": "late"}, metrics={"start": 3.0}),
        ]
    )
    assert recorder.end_open_spans() == 0
    (span,) = laminar.spans()
    assert span.name == "open"
    assert attrs(span)["braintrust.span.incomplete"] is True


def test_an_evicted_span_is_not_started_again(
    laminar: Laminar, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spans_module, "MAX_OPEN_SPANS", 1)
    recorder = BraintrustSpanRecorder(laminar.processor, laminar.provider, bridge_version=None)
    parent, other, child = "a" * 16, "c" * 16, "d" * 16
    recorder.on_rows(
        [
            _row(parent, span_attributes={"name": "parent"}, metrics={"start": 1.0}),
            # Evicts `parent`.
            _row(other, span_attributes={"name": "other"}, metrics={"start": 1.0}),
            _row(
                child,
                span_parents=[parent],
                span_attributes={"name": "child"},
                metrics={"start": 1.0, "end": 2.0},
            ),
            _row(parent, metrics={"end": 3.0}),
        ]
    )
    (span,) = laminar.spans()
    assert span.name == "child"
    assert attrs(span)[SPAN_PATH] == ("parent", "child")
    assert parent_id(span) == int(parent, 16)


def test_uninstall_restores_braintrust(laminar: Laminar, bt_logger: Any) -> None:
    originals = (_HTTPBackgroundLogger.log, _HTTPBackgroundLogger._unwrap_lazy_values)
    bridge = BraintrustBridge()
    assert bridge.install(laminar.context)
    assert (_HTTPBackgroundLogger.log, _HTTPBackgroundLogger._unwrap_lazy_values) != originals
    bridge.uninstall()
    assert (_HTTPBackgroundLogger.log, _HTTPBackgroundLogger._unwrap_lazy_values) == originals
    _scenario(bt_logger)
    assert laminar.spans() == []
