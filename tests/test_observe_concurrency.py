import asyncio
import concurrent.futures
import os
import threading
import time
from typing import cast

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext

from lmnr import Laminar, observe


def _ctx(span: ReadableSpan) -> SpanContext:
    ctx = span.get_span_context()
    assert ctx is not None
    return ctx


def _parent(span: ReadableSpan) -> SpanContext:
    assert span.parent is not None
    return span.parent


# =============================================================================
# ASYNCIO CONCURRENCY TESTS
# =============================================================================


@pytest.mark.asyncio
async def test_asyncio_parallel_spans_separate_traces(
    span_exporter: InMemorySpanExporter,
):
    """Test multiple parallel async spans live in separate traces."""

    @observe()
    async def task_a() -> str:
        await asyncio.sleep(0.01)
        return "task_a"

    @observe()
    async def task_b() -> str:
        await asyncio.sleep(0.01)
        return "task_b"

    @observe()
    async def task_c() -> str:
        await asyncio.sleep(0.01)
        return "task_c"

    # Run tasks concurrently
    results = await asyncio.gather(task_a(), task_b(), task_c())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    assert set(results) == {"task_a", "task_b", "task_c"}

    # Check all spans have different trace IDs (separate traces)
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 3, "All spans should have different trace IDs"

    # Check no span has a parent (all are root spans)
    for span in spans:
        assert span.parent is None or span.parent.span_id == 0


@pytest.mark.asyncio
async def test_asyncio_timeout_restores_parent_for_next_tool(span_exporter: InMemorySpanExporter):
    ready = asyncio.Event()

    @observe(span_type="TOOL")
    async def wait_for_input() -> None:
        _ = await ready.wait()

    @observe(span_type="TOOL")
    async def fallback() -> None:
        ready.set()

    @observe()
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
async def test_asyncio_parallel_spans_same_parent(span_exporter: InMemorySpanExporter):
    """Test multiple parallel async spans within one parent share the same trace."""

    @observe()
    async def child_task(task_id: str) -> str:
        await asyncio.sleep(0.01)
        return f"child_{task_id}"

    @observe(session_id="parent_session")
    async def parent_task() -> tuple[str, str, str]:
        # Run child tasks concurrently within the parent context
        results = await asyncio.gather(child_task("a"), child_task("b"), child_task("c"))
        return results

    result = await parent_task()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 3 children
    assert result == ["child_a", "child_b", "child_c"]

    # Find parent and child spans
    parent_span = next(s for s in spans if s.name == "parent_task")
    child_spans = [s for s in spans if s.name == "child_task"]

    assert len(child_spans) == 3
    assert (parent_span.attributes or {})[
        "lmnr.association.properties.session_id"
    ] == "parent_session"

    # Check all spans share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1, "All spans should share the same trace ID"

    # Check all child spans have the parent as their parent
    for child_span in child_spans:
        assert _parent(child_span).span_id == _ctx(parent_span).span_id


@pytest.mark.asyncio
async def test_asyncio_deeply_nested_with_parallelism(
    span_exporter: InMemorySpanExporter,
):
    """Test deeply nested async spans with some parallelism."""

    @observe()
    async def leaf_task(task_id: str) -> str:
        await asyncio.sleep(0.01)
        return f"leaf_{task_id}"

    @observe()
    async def branch_task(branch_id: str) -> tuple[str, str]:
        # Each branch runs some leaf tasks in parallel
        results = await asyncio.gather(leaf_task(f"{branch_id}_1"), leaf_task(f"{branch_id}_2"))
        return results

    @observe(session_id="root_session")
    async def root_task() -> tuple[tuple[str, str], tuple[str, str]]:
        # Run multiple branches in parallel
        results = await asyncio.gather(branch_task("branch_a"), branch_task("branch_b"))
        return results

    _results = await root_task()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 7  # 1 root + 2 branches + 4 leaves

    # Find spans by name
    root_span = next(s for s in spans if s.name == "root_task")
    branch_spans = [s for s in spans if s.name == "branch_task"]
    leaf_spans = [s for s in spans if s.name == "leaf_task"]

    assert len(branch_spans) == 2
    assert len(leaf_spans) == 4

    # All spans should be in the same trace
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # Check hierarchy
    for branch_span in branch_spans:
        assert _parent(branch_span).span_id == _ctx(root_span).span_id

    # Each leaf should have a branch as parent
    for leaf_span in leaf_spans:
        assert _parent(leaf_span).span_id in [_ctx(b).span_id for b in branch_spans]


# =============================================================================
# THREADING.THREAD CONCURRENCY TESTS
# =============================================================================


def test_threading_parallel_spans_separate_traces(span_exporter: InMemorySpanExporter):
    """Test multiple parallel thread spans live in separate traces."""

    results: list[str] = []

    @observe()
    def task_worker(task_id: str) -> str:
        time.sleep(0.01)
        result = f"task_{task_id}"
        results.append(result)
        return result

    # Create and start threads
    threads: list[threading.Thread] = []
    for i in range(3):
        thread = threading.Thread(target=task_worker, args=(str(i),))
        threads.append(thread)
        thread.start()

    # Wait for all threads to complete
    for thread in threads:
        thread.join()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    assert len(results) == 3

    # Check all spans have different trace IDs (separate traces)
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 3, "All spans should have different trace IDs"

    # Check no span has a parent (all are root spans)
    for span in spans:
        assert span.parent is None or span.parent.span_id == 0


def test_threading_parallel_spans_same_parent(span_exporter: InMemorySpanExporter):
    """Test multiple parallel thread spans within one parent share the same trace."""

    child_results: list[str] = []

    @observe()
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        result = f"child_{task_id}"
        child_results.append(result)
        return result

    @observe(session_id="parent_session")
    def parent_task() -> list[str]:
        # Create child threads within parent context
        threads: list[threading.Thread] = []
        for i in range(3):
            thread = threading.Thread(target=child_worker, args=(str(i),))
            threads.append(thread)
            thread.start()

        # Wait for all threads
        for thread in threads:
            thread.join()

        return child_results

    _results = parent_task()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 3 children
    assert len(child_results) == 3

    # Find parent and child spans
    parent_span = next(s for s in spans if s.name == "parent_task")
    child_spans = [s for s in spans if s.name == "child_worker"]

    assert len(child_spans) == 3
    assert (parent_span.attributes or {})[
        "lmnr.association.properties.session_id"
    ] == "parent_session"

    # Check all spans share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1, "All spans should share the same trace ID"

    # Check all child spans have the parent as their parent
    for child_span in child_spans:
        assert _parent(child_span).span_id == _ctx(parent_span).span_id


def test_threading_deeply_nested_with_parallelism(span_exporter: InMemorySpanExporter):
    """Test deeply nested thread spans with some parallelism."""

    leaf_results: list[str] = []

    @observe()
    def leaf_worker(task_id: str) -> str:
        time.sleep(0.01)
        result = f"leaf_{task_id}"
        leaf_results.append(result)
        return result

    @observe()
    def branch_worker(branch_id: str) -> str:
        # Each branch creates leaf threads
        threads: list[threading.Thread] = []
        for i in range(2):
            thread = threading.Thread(target=leaf_worker, args=(f"{branch_id}_{i}",))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        return f"branch_{branch_id}"

    @observe(session_id="root_session")
    def root_task() -> str:
        # Create branch threads
        threads: list[threading.Thread] = []
        for i in range(2):
            thread = threading.Thread(target=branch_worker, args=(str(i),))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        return "root_done"

    _result = root_task()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 7  # 1 root + 2 branches + 4 leaves

    # Find spans by name
    root_span = next(s for s in spans if s.name == "root_task")
    branch_spans = [s for s in spans if s.name == "branch_worker"]
    leaf_spans = [s for s in spans if s.name == "leaf_worker"]

    assert len(branch_spans) == 2
    assert len(leaf_spans) == 4

    # All spans should be in the same trace
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # Check hierarchy
    for branch_span in branch_spans:
        assert _parent(branch_span).span_id == _ctx(root_span).span_id

    # Each leaf should have a branch as parent
    for leaf_span in leaf_spans:
        assert _parent(leaf_span).span_id in [_ctx(b).span_id for b in branch_spans]


# =============================================================================
# THREADPOOLEXECUTOR CONCURRENCY TESTS
# =============================================================================


def test_threadpool_parallel_spans_separate_traces(span_exporter: InMemorySpanExporter):
    """Test multiple parallel ThreadPoolExecutor spans live in separate traces."""

    @observe()
    def task_worker(task_id: str):
        time.sleep(0.01)
        return f"task_{task_id}"

    # Use ThreadPoolExecutor to run tasks
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(task_worker, str(i)) for i in range(3)]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3
    assert len(results) == 3

    # Check all spans have different trace IDs (separate traces)
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 3, "All spans should have different trace IDs"

    # Check no span has a parent (all are root spans)
    for span in spans:
        assert span.parent is None or span.parent.span_id == 0


def test_observe_threadpool_parallel_spans_with_openai(
    span_exporter: InMemorySpanExporter,
):
    """Test multiple parallel ThreadPoolExecutor spans live in separate traces
    including auto-instrumented OpenAI spans."""
    from unittest.mock import MagicMock, patch

    from openai import OpenAI

    # Create a mock response that can be safely shared across threads
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "The capital of France is Paris."

    @observe()
    def task_worker(task_id: str) -> str:
        # Create a separate client for each thread to avoid sharing issues
        openai_client = OpenAI(api_key="test_api_key", max_retries=0)
        time.sleep(0.01)
        # Mock the OpenAI response to avoid VCR threading issues
        with patch.object(openai_client._client, "send", return_value=mock_response):
            _res = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "what is the capital of France?"}],
            )
        return f"task_{task_id}"

    # Use ThreadPoolExecutor to run tasks
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(task_worker, str(i)) for i in range(3)]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6
    assert len(results) == 3

    # There's one trace per thread
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 3, "Number of traces should match number of threads"

    for span in spans:
        if span.name == "task_worker":
            assert span.parent is None or span.parent.span_id == 0
        else:
            assert span.name == "openai.chat"
            assert span.parent is not None


@pytest.mark.vcr
def test_observe_threadpool_parallel_spans_with_langchain(
    span_exporter: InMemorySpanExporter,
):
    """Test multiple parallel ThreadPoolExecutor spans live in separate traces
    including auto-instrumented LangChain spans. LangChain hands the call off to
    the OpenAI instrumentation, so the LLM span is `openai.chat`."""
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    @observe()
    def task_worker(task_id: str):
        openai_client = ChatOpenAI(
            model="gpt-6-luna",
            api_key=SecretStr(os.getenv("OPENAI_API_KEY", "test-api-key")),
        )
        time.sleep(0.01)
        _res = openai_client.invoke([{"role": "user", "content": "what is the capital of France?"}])
        return f"task_{task_id}"

    # Use ThreadPoolExecutor to run tasks
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(task_worker, str(i)) for i in range(3)]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6
    assert len(results) == 3

    # There's one trace per thread
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 3, "Number of traces should match number of threads"

    for span in spans:
        if span.name == "task_worker":
            assert span.parent is None or span.parent.span_id == 0
        else:
            assert span.name == "openai.chat"
            assert span.parent is not None
            assert isinstance((span.attributes or {})["lmnr.span.path"], tuple)
            assert len(cast(list[str], (span.attributes or {})["lmnr.span.path"])) == 2
            assert isinstance((span.attributes or {})["lmnr.span.ids_path"], tuple)
            assert len(cast(list[str], (span.attributes or {})["lmnr.span.ids_path"])) == 2


def test_threadpool_parallel_spans_same_parent(span_exporter: InMemorySpanExporter):
    """Test multiple parallel ThreadPoolExecutor spans within one parent share the same trace."""

    @observe()
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"child_{task_id}"

    @observe(session_id="parent_session")
    def parent_task() -> list[str]:
        # Use ThreadPoolExecutor within parent context
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(child_worker, str(i)) for i in range(3)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        return results

    result = parent_task()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 3 children
    assert len(result) == 3

    # Find parent and child spans
    parent_span = next(s for s in spans if s.name == "parent_task")
    child_spans = [s for s in spans if s.name == "child_worker"]

    assert len(child_spans) == 3
    assert (parent_span.attributes or {})[
        "lmnr.association.properties.session_id"
    ] == "parent_session"

    # Check all spans share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1, "All spans should share the same trace ID"

    # Check all child spans have the parent as their parent
    for child_span in child_spans:
        assert _parent(child_span).span_id == _ctx(parent_span).span_id


def test_threadpool_deeply_nested_with_parallelism(span_exporter: InMemorySpanExporter):
    """Test deeply nested ThreadPoolExecutor spans with some parallelism."""

    @observe()
    def leaf_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"leaf_{task_id}"

    @observe()
    def branch_worker(branch_id: str) -> list[str]:
        # Each branch uses ThreadPoolExecutor for leaf tasks
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(leaf_worker, f"{branch_id}_{i}") for i in range(2)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        return results

    @observe(session_id="root_session")
    def root_task() -> list[list[str]]:
        # Use ThreadPoolExecutor for branch tasks
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(branch_worker, str(i)) for i in range(2)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        return results

    _results = root_task()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 7  # 1 root + 2 branches + 4 leaves

    # Find spans by name
    root_span = next(s for s in spans if s.name == "root_task")
    branch_spans = [s for s in spans if s.name == "branch_worker"]
    leaf_spans = [s for s in spans if s.name == "leaf_worker"]

    assert len(branch_spans) == 2
    assert len(leaf_spans) == 4

    # All spans should be in the same trace
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # Check hierarchy
    for branch_span in branch_spans:
        assert _parent(branch_span).span_id == _ctx(root_span).span_id

    # Each leaf should have a branch as parent
    for leaf_span in leaf_spans:
        assert _parent(leaf_span).span_id in [_ctx(b).span_id for b in branch_spans]


# =============================================================================
# MIXED CONCURRENCY TESTS
# =============================================================================


@pytest.mark.asyncio
async def test_mixed_concurrency_isolation(span_exporter: InMemorySpanExporter):
    """Test that different concurrency models don't interfere with each other."""

    async_result: list[str] = []
    thread_result: list[str] = []

    @observe()
    async def async_task() -> str:
        await asyncio.sleep(0.01)
        async_result.append("async_done")
        return "async_task"

    @observe()
    def thread_task() -> str:
        time.sleep(0.01)
        thread_result.append("thread_done")
        return "thread_task"

    @observe()
    def threadpool_task() -> str:
        time.sleep(0.01)
        return "threadpool_task"

    # Run different concurrency models simultaneously
    async_future = asyncio.create_task(async_task())

    thread = threading.Thread(target=thread_task)
    thread.start()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        threadpool_future = executor.submit(threadpool_task)
        _tp_res = threadpool_future.result()

    await async_future
    thread.join()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 3

    # Each should be in a separate trace
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 3, "All spans should have different trace IDs"

    # All should be root spans
    for span in spans:
        assert span.parent is None or span.parent.span_id == 0

    # Check span names
    span_names = {span.name for span in spans}
    assert span_names == {"async_task", "thread_task", "threadpool_task"}


# =============================================================================
# START_ACTIVE_SPAN CONCURRENCY TESTS
# =============================================================================


@pytest.mark.asyncio
async def test_start_active_span_asyncio_parallel_with_observe(
    span_exporter: InMemorySpanExporter,
):
    """Test start_active_span with parallel async tasks and observe decorator."""

    @observe()
    async def child_task(task_id: str) -> str:
        await asyncio.sleep(0.01)
        return f"child_{task_id}"

    from lmnr import Laminar

    span = Laminar.start_active_span("parent")
    results = await asyncio.gather(child_task("a"), child_task("b"), child_task("c"))
    span.end()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 3 children
    assert set(results) == {"child_a", "child_b", "child_c"}

    parent_span = next(s for s in spans if s.name == "parent")
    child_spans = [s for s in spans if s.name == "child_task"]

    # All spans should share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # All children should have parent as their parent
    for child_span in child_spans:
        assert _parent(child_span).span_id == _ctx(parent_span).span_id
        assert cast(list[str], (child_span.attributes or {})["lmnr.span.path"])[0] == "parent"


def test_start_active_span_threading_parallel_with_observe(
    span_exporter: InMemorySpanExporter,
):
    """Test start_active_span with parallel threads and observe decorator."""
    from lmnr import Laminar

    results: list[str] = []

    @observe()
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        result = f"child_{task_id}"
        results.append(result)
        return result

    span = Laminar.start_active_span("parent")

    # Create and start threads
    threads: list[threading.Thread] = []
    for i in range(3):
        thread = threading.Thread(target=child_worker, args=(str(i),))
        threads.append(thread)
        thread.start()

    # Wait for all threads
    for thread in threads:
        thread.join()

    span.end()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 3 children
    assert len(results) == 3

    parent_span = next(s for s in spans if s.name == "parent")
    child_spans = [s for s in spans if s.name == "child_worker"]

    # All spans should share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # All children should have parent as their parent
    for child_span in child_spans:
        assert _parent(child_span).span_id == _ctx(parent_span).span_id
        assert cast(list[str], (child_span.attributes or {})["lmnr.span.path"])[0] == "parent"


def test_start_active_span_threadpool_parallel_with_observe(
    span_exporter: InMemorySpanExporter,
):
    """Test start_active_span with ThreadPoolExecutor and observe decorator."""

    @observe()
    def child_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"child_{task_id}"

    span = Laminar.start_active_span("parent")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(child_worker, str(i)) for i in range(3)]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]

    span.end()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 4  # 1 parent + 3 children
    assert len(results) == 3

    parent_span = next(s for s in spans if s.name == "parent")
    child_spans = [s for s in spans if s.name == "child_worker"]

    # All spans should share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # All children should have parent as their parent
    for child_span in child_spans:
        assert _parent(child_span).span_id == _ctx(parent_span).span_id
        assert cast(list[str], (child_span.attributes or {})["lmnr.span.path"])[0] == "parent"


def test_start_active_span_nested_threading_with_observe(
    span_exporter: InMemorySpanExporter,
):
    """Test nested start_active_span with threading and observe decorator."""
    from lmnr import Laminar

    @observe()
    def leaf_worker(task_id: str) -> str:
        time.sleep(0.01)
        return f"leaf_{task_id}"

    def branch_worker(branch_id: str):
        span = Laminar.start_active_span(f"branch_{branch_id}")

        threads: list[threading.Thread] = []
        for i in range(2):
            thread = threading.Thread(target=leaf_worker, args=(f"{branch_id}_{i}",))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        span.end()

    outer_span = Laminar.start_active_span("root")

    threads: list[threading.Thread] = []
    for i in range(2):
        thread = threading.Thread(target=branch_worker, args=(str(i),))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    outer_span.end()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 7  # 1 root + 2 branches + 4 leaves

    root_span = next(s for s in spans if s.name == "root")
    branch_spans = [s for s in spans if "branch_" in s.name]
    leaf_spans = [s for s in spans if s.name == "leaf_worker"]

    assert len(branch_spans) == 2
    assert len(leaf_spans) == 4

    # All spans should share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # Check hierarchy
    for branch_span in branch_spans:
        assert _parent(branch_span).span_id == _ctx(root_span).span_id
        assert cast(list[str], (branch_span.attributes or {})["lmnr.span.path"])[0] == "root"

    for leaf_span in leaf_spans:
        assert _parent(leaf_span).span_id in [_ctx(b).span_id for b in branch_spans]
        assert cast(list[str], (leaf_span.attributes or {})["lmnr.span.path"])[0] == "root"


@pytest.mark.asyncio
async def test_start_active_span_nested_asyncio_with_observe(
    span_exporter: InMemorySpanExporter,
):
    """Test nested start_active_span with asyncio and observe decorator."""

    @observe()
    async def leaf_task(task_id: str):
        await asyncio.sleep(0.01)
        return f"leaf_{task_id}"

    async def branch_task(branch_id: str):
        span = Laminar.start_active_span(f"branch_{branch_id}")

        results = await asyncio.gather(leaf_task(f"{branch_id}_1"), leaf_task(f"{branch_id}_2"))

        span.end()
        return results

    outer_span = Laminar.start_active_span("root")

    _results = await asyncio.gather(branch_task("a"), branch_task("b"))

    outer_span.end()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 7  # 1 root + 2 branches + 4 leaves

    root_span = next(s for s in spans if s.name == "root")
    branch_spans = [s for s in spans if "branch_" in s.name]
    leaf_spans = [s for s in spans if s.name == "leaf_task"]

    assert len(branch_spans) == 2
    assert len(leaf_spans) == 4

    # All spans should share the same trace ID
    trace_ids = [_ctx(span).trace_id for span in spans]
    assert len(set(trace_ids)) == 1

    # Check hierarchy
    for branch_span in branch_spans:
        assert _parent(branch_span).span_id == _ctx(root_span).span_id
        assert cast(list[str], (branch_span.attributes or {})["lmnr.span.path"])[0] == "root"

    for leaf_span in leaf_spans:
        assert _parent(leaf_span).span_id in [_ctx(b).span_id for b in branch_spans]
        assert cast(list[str], (leaf_span.attributes or {})["lmnr.span.path"])[0] == "root"


def test_start_active_span_threadpool_context_isolation_with_observe(
    span_exporter: InMemorySpanExporter,
):
    """Test that start_active_span properly isolates context in ThreadPoolExecutor with observe."""
    from lmnr import Laminar

    @observe()
    def inner_work():
        time.sleep(0.01)
        return "inner_done"

    def worker(task_id: str):
        span = Laminar.start_active_span(f"worker_{task_id}")
        result = inner_work()
        Laminar.set_span_output(f"output_{task_id}")
        span.end()
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(worker, str(i)) for i in range(3)]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 6  # 3 workers + 3 inner_work spans
    assert len(results) == 3

    worker_spans = [s for s in spans if "worker_" in s.name]
    inner_spans = [s for s in spans if s.name == "inner_work"]

    assert len(worker_spans) == 3
    assert len(inner_spans) == 3

    # Each worker should be in a different trace
    trace_ids = [_ctx(span).trace_id for span in worker_spans]
    assert len(set(trace_ids)) == 3

    # Each inner span should be a child of its corresponding worker
    for inner_span in inner_spans:
        parent_id = _parent(inner_span).span_id
        assert any(_ctx(w).span_id == parent_id for w in worker_spans)
