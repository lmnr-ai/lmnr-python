"""Span context across asyncio, threads and thread pools.

Every shared scenario runs once per span API (`span_api`): `@observe()` and
`with Laminar.start_as_current_span(...)` go through the same context-attach and
threading-instrumentation path, so the bodies are written once.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import os
import threading
import time
from collections.abc import Callable, Coroutine, Sequence
from typing import Any, ParamSpec, Protocol, TypeVar, cast
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext
from pydantic import SecretStr

from lmnr import Laminar, observe

P = ParamSpec("P")
R = TypeVar("R")


class _SyncDecorator(Protocol):
    def __call__(self, func: Callable[P, R], /) -> Callable[P, R]: ...


class _AsyncDecorator(Protocol):
    def __call__(
        self, func: Callable[P, Coroutine[Any, Any, R]], /
    ) -> Callable[P, Coroutine[Any, Any, R]]: ...


class SpanApi:
    """Opens a span around a function, either with `@observe()` or with
    `Laminar.start_as_current_span` + `set_trace_session_id` / `set_span_output`."""

    def __init__(self, kind: str):
        self.kind: str = kind

    def traced(self, name: str, session_id: str | None = None) -> _SyncDecorator:
        if self.kind == "observe":
            return cast(_SyncDecorator, observe(name=name, session_id=session_id))

        def decorator(func: Callable[P, R]) -> Callable[P, R]:
            @functools.wraps(func)
            def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                with Laminar.start_as_current_span(name):
                    if session_id:
                        Laminar.set_trace_session_id(session_id)
                    result = func(*args, **kwargs)
                    Laminar.set_span_output(result)
                    return result

            return wrapper

        return cast(_SyncDecorator, decorator)

    def atraced(self, name: str, session_id: str | None = None) -> _AsyncDecorator:
        if self.kind == "observe":
            return cast(_AsyncDecorator, observe(name=name, session_id=session_id))

        def decorator(
            func: Callable[P, Coroutine[Any, Any, R]],
        ) -> Callable[P, Coroutine[Any, Any, R]]:
            @functools.wraps(func)
            async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                with Laminar.start_as_current_span(name):
                    if session_id:
                        Laminar.set_trace_session_id(session_id)
                    result = await func(*args, **kwargs)
                    Laminar.set_span_output(result)
                    return result

            return wrapper

        return cast(_AsyncDecorator, decorator)


@pytest.fixture(params=["observe", "start_as_current_span"])
def span_api(request: pytest.FixtureRequest) -> SpanApi:
    return SpanApi(cast(str, request.param))


@pytest.fixture
def default_cassette_name(request: pytest.FixtureRequest) -> str:
    # One cassette per test, shared by both span APIs: the HTTP traffic is identical.
    return cast(pytest.Function, request.node).originalname


# =============================================================================
# Helpers
# =============================================================================


def _ctx(span: ReadableSpan) -> SpanContext:
    ctx = span.get_span_context()
    assert ctx is not None
    return ctx


def _parent(span: ReadableSpan) -> SpanContext:
    assert span.parent is not None
    return span.parent


def _path(span: ReadableSpan) -> list[str]:
    return cast(list[str], (span.attributes or {})["lmnr.span.path"])


def _is_root(span: ReadableSpan) -> bool:
    return span.parent is None or span.parent.span_id == 0


def _named(spans: Sequence[ReadableSpan], name: str) -> list[ReadableSpan]:
    return [s for s in spans if s.name == name]


def _run_threads(target: Callable[[str], object], args: Sequence[str]) -> None:
    threads = [threading.Thread(target=target, args=(arg,)) for arg in args]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _run_pool(target: Callable[[str], R], args: Sequence[str]) -> list[R]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args)) as executor:
        futures = [executor.submit(target, arg) for arg in args]
        return [future.result() for future in concurrent.futures.as_completed(futures)]


def _assert_separate_roots(spans: Sequence[ReadableSpan], count: int) -> None:
    assert len(spans) == count
    assert len({_ctx(s).trace_id for s in spans}) == count, "Spans should be in separate traces"
    assert all(_is_root(s) for s in spans)


def _assert_fan_out(
    spans: Sequence[ReadableSpan],
    parent_name: str,
    child_name: str,
    count: int,
    session_id: str | None = None,
) -> None:
    """One parent span with `count` direct children, all in one trace."""
    assert len(spans) == count + 1
    parent = _named(spans, parent_name)[0]
    children = _named(spans, child_name)
    assert len(children) == count
    if session_id:
        assert (parent.attributes or {})["lmnr.association.properties.session_id"] == session_id
    assert len({_ctx(s).trace_id for s in spans}) == 1, "Spans should share one trace"
    for child in children:
        assert _parent(child).span_id == _ctx(parent).span_id
        assert _path(child)[0] == parent_name


def _assert_tree(
    spans: Sequence[ReadableSpan],
    root_name: str,
    branch_name: str,
    leaf_name: str,
    session_id: str | None = None,
) -> None:
    """A root with two branches of two leaves each, all in one trace."""
    assert len(spans) == 7
    root = _named(spans, root_name)[0]
    branches = _named(spans, branch_name)
    leaves = _named(spans, leaf_name)
    assert len(branches) == 2
    assert len(leaves) == 4
    if session_id:
        assert (root.attributes or {})["lmnr.association.properties.session_id"] == session_id
    assert len({_ctx(s).trace_id for s in spans}) == 1
    for branch in branches:
        assert _parent(branch).span_id == _ctx(root).span_id
        assert _path(branch)[0] == root_name
    branch_ids = {_ctx(b).span_id for b in branches}
    for leaf in leaves:
        assert _parent(leaf).span_id in branch_ids
        assert _path(leaf)[0] == root_name


# =============================================================================
# ASYNCIO
# =============================================================================


@pytest.mark.asyncio
async def test_asyncio_parallel_spans_separate_traces(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    def make_task(name: str) -> Callable[[], Coroutine[Any, Any, str]]:
        @span_api.atraced(name)
        async def task() -> str:
            await asyncio.sleep(0.01)
            return name

        return task

    results = await asyncio.gather(*(make_task(n)() for n in ("task_a", "task_b", "task_c")))

    assert set(results) == {"task_a", "task_b", "task_c"}
    _assert_separate_roots(span_exporter.get_finished_spans(), 3)


@pytest.mark.asyncio
async def test_asyncio_timeout_restores_parent_for_next_tool(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    ready = asyncio.Event()

    @span_api.atraced("wait_for_input")
    async def wait_for_input() -> None:
        _ = await ready.wait()

    @span_api.atraced("fallback")
    async def fallback() -> None:
        ready.set()

    @span_api.atraced("run_agent")
    async def run_agent() -> None:
        # The timeout cancels the current task, so the fallback runs in the same context.
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0):
                await wait_for_input()
        await fallback()

    await run_agent()

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    assert set(spans) == {"run_agent", "wait_for_input", "fallback"}
    assert _parent(spans["wait_for_input"]) == _ctx(spans["run_agent"])
    assert _parent(spans["fallback"]) == _ctx(spans["run_agent"])
    assert Laminar.get_current_span() is None


@pytest.mark.asyncio
async def test_asyncio_parallel_spans_same_parent(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.atraced("child_task")
    async def child_task(task_id: str) -> str:
        await asyncio.sleep(0.01)
        return f"child_{task_id}"

    @span_api.atraced("parent_task", session_id="parent_session")
    async def parent_task() -> list[str]:
        return list(await asyncio.gather(child_task("a"), child_task("b"), child_task("c")))

    assert await parent_task() == ["child_a", "child_b", "child_c"]
    _assert_fan_out(
        span_exporter.get_finished_spans(), "parent_task", "child_task", 3, "parent_session"
    )


@pytest.mark.asyncio
async def test_asyncio_deeply_nested_with_parallelism(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.atraced("leaf_task")
    async def leaf_task(task_id: str) -> str:
        await asyncio.sleep(0.01)
        return f"leaf_{task_id}"

    @span_api.atraced("branch_task")
    async def branch_task(branch_id: str) -> list[str]:
        return list(await asyncio.gather(leaf_task(f"{branch_id}_1"), leaf_task(f"{branch_id}_2")))

    @span_api.atraced("root_task", session_id="root_session")
    async def root_task() -> list[list[str]]:
        return list(await asyncio.gather(branch_task("a"), branch_task("b")))

    _ = await root_task()

    _assert_tree(
        span_exporter.get_finished_spans(), "root_task", "branch_task", "leaf_task", "root_session"
    )


# =============================================================================
# THREADING.THREAD
# =============================================================================


def test_threading_parallel_spans_separate_traces(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    results: list[str] = []

    @span_api.traced("task_worker")
    def task_worker(task_id: str) -> str:
        time.sleep(0.01)
        results.append(f"task_{task_id}")
        return f"task_{task_id}"

    _run_threads(task_worker, ["0", "1", "2"])

    assert len(results) == 3
    _assert_separate_roots(span_exporter.get_finished_spans(), 3)


def test_threading_parallel_spans_same_parent(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    results: list[str] = []

    @span_api.traced("child_worker")
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        results.append(f"child_{task_id}")
        return f"child_{task_id}"

    @span_api.traced("parent_task", session_id="parent_session")
    def parent_task() -> None:
        _run_threads(child_worker, ["0", "1", "2"])

    parent_task()

    assert len(results) == 3
    _assert_fan_out(
        span_exporter.get_finished_spans(), "parent_task", "child_worker", 3, "parent_session"
    )


def test_threading_deeply_nested_with_parallelism(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.traced("leaf_worker")
    def leaf_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"leaf_{task_id}"

    @span_api.traced("branch_worker")
    def branch_worker(branch_id: str) -> None:
        _run_threads(leaf_worker, [f"{branch_id}_0", f"{branch_id}_1"])

    @span_api.traced("root_task", session_id="root_session")
    def root_task() -> None:
        _run_threads(branch_worker, ["0", "1"])

    root_task()

    _assert_tree(
        span_exporter.get_finished_spans(),
        "root_task",
        "branch_worker",
        "leaf_worker",
        "root_session",
    )


# =============================================================================
# THREADPOOLEXECUTOR
# =============================================================================


def test_threadpool_parallel_spans_separate_traces(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.traced("task_worker")
    def task_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"task_{task_id}"

    assert len(_run_pool(task_worker, ["0", "1", "2"])) == 3
    _assert_separate_roots(span_exporter.get_finished_spans(), 3)


def test_threadpool_parallel_spans_same_parent(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.traced("child_worker")
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"child_{task_id}"

    @span_api.traced("parent_task", session_id="parent_session")
    def parent_task() -> list[str]:
        return _run_pool(child_worker, ["0", "1", "2"])

    assert len(parent_task()) == 3
    _assert_fan_out(
        span_exporter.get_finished_spans(), "parent_task", "child_worker", 3, "parent_session"
    )


def test_threadpool_deeply_nested_with_parallelism(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.traced("leaf_worker")
    def leaf_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"leaf_{task_id}"

    @span_api.traced("branch_worker")
    def branch_worker(branch_id: str) -> list[str]:
        return _run_pool(leaf_worker, [f"{branch_id}_0", f"{branch_id}_1"])

    @span_api.traced("root_task", session_id="root_session")
    def root_task() -> list[list[str]]:
        return _run_pool(branch_worker, ["0", "1"])

    _ = root_task()

    _assert_tree(
        span_exporter.get_finished_spans(),
        "root_task",
        "branch_worker",
        "leaf_worker",
        "root_session",
    )


def test_threadpool_parallel_spans_with_openai(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    """One trace per worker, each with its auto-instrumented OpenAI span."""
    from openai import OpenAI

    # A mock response that can be shared across threads (VCR is not thread-safe).
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "The capital of France is Paris."

    @span_api.traced("task_worker")
    def task_worker(task_id: str) -> str:
        openai_client = OpenAI(api_key="test_api_key", max_retries=0)
        time.sleep(0.01)
        with patch.object(openai_client._client, "send", return_value=mock_response):
            _ = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "what is the capital of France?"}],
            )
        return f"task_{task_id}"

    assert len(_run_pool(task_worker, ["0", "1", "2"])) == 3

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6
    assert len({_ctx(s).trace_id for s in spans}) == 3, "One trace per thread"
    for span in spans:
        if span.name == "task_worker":
            assert _is_root(span)
        else:
            assert span.name == "openai.chat"
            assert span.parent is not None


@pytest.mark.vcr
def test_threadpool_parallel_spans_with_langchain(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    """One trace per worker. LangChain hands the call off to the OpenAI
    instrumentation, so the LLM span is `openai.chat`."""
    from langchain_openai import ChatOpenAI

    @span_api.traced("task_worker")
    def task_worker(task_id: str) -> str:
        openai_client = ChatOpenAI(
            model="gpt-6-luna",
            api_key=SecretStr(os.getenv("OPENAI_API_KEY", "test-api-key")),
        )
        time.sleep(0.01)
        _ = openai_client.invoke([{"role": "user", "content": "what is the capital of France?"}])
        return f"task_{task_id}"

    assert len(_run_pool(task_worker, ["0", "1", "2"])) == 3

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6
    assert len({_ctx(s).trace_id for s in spans}) == 3, "One trace per thread"
    for span in spans:
        if span.name == "task_worker":
            assert _is_root(span)
        else:
            assert span.name == "openai.chat"
            assert span.parent is not None
            attributes = span.attributes or {}
            assert isinstance(attributes["lmnr.span.path"], tuple)
            assert len(_path(span)) == 2
            assert isinstance(attributes["lmnr.span.ids_path"], tuple)
            assert len(attributes["lmnr.span.ids_path"]) == 2


# =============================================================================
# THREADPOOLEXECUTOR: start_as_current_span only
# =============================================================================


def test_threadpool_exception_handling(span_exporter: InMemorySpanExporter):
    """A task that raises in a pool still ends its span under the parent."""

    def failing_worker(task_id: str) -> str:
        with Laminar.start_as_current_span("failing_worker"):
            time.sleep(0.01)
            Laminar.set_span_output(f"task_{task_id}_started")
            if task_id == "fail":
                raise ValueError(f"Task {task_id} failed")
            return f"task_{task_id}_success"

    def success_worker(task_id: str) -> str:
        with Laminar.start_as_current_span("success_worker"):
            time.sleep(0.01)
            result = f"task_{task_id}_success"
            Laminar.set_span_output(result)
            return result

    def parent_task() -> list[str]:
        with Laminar.start_as_current_span("parent_task"):
            Laminar.set_trace_session_id("exception_session")
            results: list[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = [
                    executor.submit(failing_worker, "fail"),
                    executor.submit(success_worker, "success1"),
                    executor.submit(success_worker, "success2"),
                ]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        results.append(future.result())
                    except ValueError as e:
                        results.append(f"error: {e!s}")
            Laminar.set_span_output(results)
            return results

    result = parent_task()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 1 failing + 2 success
    assert len(result) == 3

    parent_span = _named(spans, "parent_task")[0]
    failing_spans = _named(spans, "failing_worker")
    success_spans = _named(spans, "success_worker")
    assert len(failing_spans) == 1
    assert len(success_spans) == 2

    assert _parent(failing_spans[0]).span_id == _ctx(parent_span).span_id
    assert _parent(success_spans[0]).span_id == _ctx(parent_span).span_id
    assert len({_ctx(s).trace_id for s in spans}) == 1

    assert any("error:" in r for r in result)
    assert any("success" in r for r in result)


def test_threadpool_context_propagation_with_metadata(
    span_exporter: InMemorySpanExporter,
):
    """Attributes set on spans inside pool workers stay on those spans."""

    def metadata_worker(task_id: str, metadata: dict[str, str | int]) -> str:
        with Laminar.start_as_current_span("metadata_worker") as span:
            time.sleep(0.01)
            for key, value in metadata.items():
                span.set_attribute(f"custom.{key}", value)
            result = f"task_{task_id}_with_metadata"
            Laminar.set_span_output(result)
            return result

    def parent_task() -> list[str]:
        with Laminar.start_as_current_span("parent_task") as parent_span:
            Laminar.set_trace_session_id("metadata_session")
            parent_span.set_attribute("parent.type", "metadata_test")
            parent_span.set_attribute("parent.worker_count", 3)

            metadata_list: list[dict[str, str | int]] = [
                {"worker_id": 0, "batch": "A", "priority": "high"},
                {"worker_id": 1, "batch": "B", "priority": "medium"},
                {"worker_id": 2, "batch": "A", "priority": "low"},
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = [
                    executor.submit(metadata_worker, str(i), metadata_list[i]) for i in range(3)
                ]
                results = [future.result() for future in concurrent.futures.as_completed(futures)]
            Laminar.set_span_output(results)
            return results

    assert len(parent_task()) == 3

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 3 workers
    parent_span = _named(spans, "parent_task")[0]
    worker_spans = _named(spans, "metadata_worker")
    assert len(worker_spans) == 3

    assert (parent_span.attributes or {})["parent.type"] == "metadata_test"
    assert (parent_span.attributes or {})["parent.worker_count"] == 3
    for worker_span in worker_spans:
        attributes = worker_span.attributes or {}
        assert "custom.worker_id" in attributes
        assert "custom.batch" in attributes
        assert "custom.priority" in attributes
        assert _parent(worker_span).span_id == _ctx(parent_span).span_id
    assert len({_ctx(s).trace_id for s in spans}) == 1


def test_threadpool_executor_reuse_across_contexts(span_exporter: InMemorySpanExporter):
    """A pool's threads are reused across submits; each submit still gets the
    submitter's context, not a stale one from the thread's previous task."""

    def reusable_worker(task_id: str, context_name: str) -> str:
        with Laminar.start_as_current_span("reusable_worker"):
            time.sleep(0.01)
            result = f"{context_name}_task_{task_id}"
            Laminar.set_span_output(result)
            return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as shared_executor:

        def run_context(name: str, session_id: str) -> list[str]:
            with Laminar.start_as_current_span(name):
                Laminar.set_trace_session_id(session_id)
                futures = [shared_executor.submit(reusable_worker, str(i), name) for i in range(2)]
                results = [future.result() for future in concurrent.futures.as_completed(futures)]
                Laminar.set_span_output(results)
                return results

        assert len(run_context("context_one", "reuse_session_1")) == 2
        assert len(run_context("context_two", "reuse_session_2")) == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6  # 2 contexts + 4 workers (2 per context)
    context_one_spans = _named(spans, "context_one")
    context_two_spans = _named(spans, "context_two")
    worker_spans = _named(spans, "reusable_worker")
    assert len(context_one_spans) == 1
    assert len(context_two_spans) == 1
    assert len(worker_spans) == 4

    assert len({_ctx(s).trace_id for s in spans}) == 2, "Should have 2 separate traces"
    for context_span in (context_one_spans[0], context_two_spans[0]):
        workers = [s for s in worker_spans if _ctx(s).trace_id == _ctx(context_span).trace_id]
        assert len(workers) == 2
        # Folded in from the old `test_threadpool_sequential_vs_parallel_execution`:
        # reused pool threads parent their spans to the submitter's span.
        for worker in workers:
            assert _parent(worker).span_id == _ctx(context_span).span_id


# =============================================================================
# MIXED CONCURRENCY
# =============================================================================


@pytest.mark.asyncio
async def test_mixed_concurrency_isolation(span_exporter: InMemorySpanExporter, span_api: SpanApi):
    """An asyncio task, a thread and a pool task running at the same time each
    get their own root span."""
    # Every task waits here inside its span, so all three spans are open at once.
    # If one of them can't start until another finishes, the barrier times out.
    barrier = threading.Barrier(3, timeout=5)

    @span_api.atraced("async_task")
    async def async_task() -> str:
        _ = await asyncio.to_thread(barrier.wait)
        return "async_task"

    @span_api.traced("thread_task")
    def thread_task() -> str:
        _ = barrier.wait()
        return "thread_task"

    @span_api.traced("threadpool_task")
    def threadpool_task() -> str:
        _ = barrier.wait()
        return "threadpool_task"

    thread = threading.Thread(target=thread_task)
    thread.start()
    loop = asyncio.get_running_loop()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        results = await asyncio.gather(
            async_task(), loop.run_in_executor(executor, threadpool_task)
        )
    await asyncio.to_thread(thread.join)

    assert results == ["async_task", "threadpool_task"]
    spans = span_exporter.get_finished_spans()
    _assert_separate_roots(spans, 3)
    assert {span.name for span in spans} == {"async_task", "thread_task", "threadpool_task"}
    # The three spans overlap in time.
    assert max(cast(int, s.start_time) for s in spans) < min(cast(int, s.end_time) for s in spans)


# =============================================================================
# start_active_span parents, children opened with either span API
# =============================================================================


@pytest.mark.asyncio
async def test_start_active_span_asyncio_parallel(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.atraced("child")
    async def child_task(task_id: str) -> str:
        await asyncio.sleep(0.01)
        return f"child_{task_id}"

    span = Laminar.start_active_span("parent")
    results = await asyncio.gather(child_task("a"), child_task("b"), child_task("c"))
    span.end()

    assert set(results) == {"child_a", "child_b", "child_c"}
    _assert_fan_out(span_exporter.get_finished_spans(), "parent", "child", 3)


def test_start_active_span_threading_parallel(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    results: list[str] = []

    @span_api.traced("child")
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        results.append(f"child_{task_id}")
        return f"child_{task_id}"

    span = Laminar.start_active_span("parent")
    _run_threads(child_worker, ["0", "1", "2"])
    span.end()

    assert len(results) == 3
    _assert_fan_out(span_exporter.get_finished_spans(), "parent", "child", 3)


def test_start_active_span_threadpool_parallel(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.traced("child")
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"child_{task_id}"

    span = Laminar.start_active_span("parent")
    results = _run_pool(child_worker, ["0", "1", "2"])
    span.end()

    assert len(results) == 3
    _assert_fan_out(span_exporter.get_finished_spans(), "parent", "child", 3)


def test_start_active_span_nested_threading(span_exporter: InMemorySpanExporter, span_api: SpanApi):
    @span_api.traced("leaf")
    def leaf_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"leaf_{task_id}"

    def branch_worker(branch_id: str) -> None:
        span = Laminar.start_active_span("branch")
        _run_threads(leaf_worker, [f"{branch_id}_0", f"{branch_id}_1"])
        span.end()

    outer_span = Laminar.start_active_span("root")
    _run_threads(branch_worker, ["0", "1"])
    outer_span.end()

    _assert_tree(span_exporter.get_finished_spans(), "root", "branch", "leaf")


@pytest.mark.asyncio
async def test_start_active_span_nested_asyncio(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    @span_api.atraced("leaf")
    async def leaf_task(task_id: str) -> str:
        await asyncio.sleep(0.01)
        return f"leaf_{task_id}"

    async def branch_task(branch_id: str) -> list[str]:
        span = Laminar.start_active_span("branch")
        results = await asyncio.gather(leaf_task(f"{branch_id}_1"), leaf_task(f"{branch_id}_2"))
        span.end()
        return list(results)

    outer_span = Laminar.start_active_span("root")
    _ = await asyncio.gather(branch_task("a"), branch_task("b"))
    outer_span.end()

    _assert_tree(span_exporter.get_finished_spans(), "root", "branch", "leaf")


def test_start_active_span_threadpool_context_isolation(
    span_exporter: InMemorySpanExporter, span_api: SpanApi
):
    """A `start_active_span` opened inside a pool worker parents only that
    worker's spans."""

    @span_api.traced("inner")
    def inner_work() -> str:
        time.sleep(0.01)
        return "inner_done"

    def worker(task_id: str) -> str:
        span = Laminar.start_active_span(f"worker_{task_id}")
        result = inner_work()
        Laminar.set_span_output(f"output_{task_id}")
        span.end()
        return result

    assert len(_run_pool(worker, ["0", "1", "2"])) == 3

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6  # 3 workers + 3 inner spans
    worker_spans = [s for s in spans if s.name.startswith("worker_")]
    inner_spans = _named(spans, "inner")
    assert len(worker_spans) == 3
    assert len(inner_spans) == 3

    assert len({_ctx(s).trace_id for s in worker_spans}) == 3
    worker_ids = {_ctx(w).span_id for w in worker_spans}
    for inner_span in inner_spans:
        assert _parent(inner_span).span_id in worker_ids
