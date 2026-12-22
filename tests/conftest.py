import asyncio
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _vcr_leaks import check_and_restore
from opentelemetry import context as context_api
from opentelemetry.context import Context
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from lmnr import Laminar
from lmnr.opentelemetry_lib.tracing import clear_tracing_state, init_tracing
from lmnr.opentelemetry_lib.tracing.instruments import Instruments
from lmnr.opentelemetry_lib.tracing.wrapper import _detach_log_processor, get_tracer_wrapper
from lmnr.sdk.client.asynchronous.async_client import AsyncLaminarClient
from lmnr.sdk.client.synchronous.sync_client import LaminarClient

pytest_plugins = ("pytest_asyncio",)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    """Fail the test whose VCR patches outlive it (see `tests/_vcr_leaks.py`).
    A hook, not a fixture: it must run after pytest-recording's cassette closes."""
    try:
        return (yield)
    finally:
        report = check_and_restore(item.nodeid)
        if report is not None:
            pytest.fail(report, pytrace=False)


@pytest.fixture(scope="session")
def span_exporter() -> SpanExporter:
    exporter = InMemorySpanExporter()

    # Partially mock init_tracing to inject our exporter. Patch the name as
    # imported into laminar.py — that is where the lookup happens.
    def mock_init_tracing(*args: Any, **kwargs: Any):
        new_kwargs = kwargs.copy()
        new_kwargs["exporter"] = exporter
        return init_tracing(*args, **new_kwargs)

    with patch(
        "lmnr.sdk.laminar.init_tracing",
        side_effect=mock_init_tracing,
    ):
        # Block PYDANTIC_AI so the raw-provider instrumentor tests still
        # receive the SDK-level spans they expect. Without this, having
        # `pydantic-ai-slim` installed in the test environment would cause
        # `init_instrumentations` to auto-remove OPENAI/ANTHROPIC/... from the
        # default set in favor of pydantic_ai's own GenAI spans. Block
        # GOOGLE_ADK too: `google-adk` is
        # also a pinned dev dependency, and its presence would otherwise
        # auto-remove GOOGLE_GENAI from this session-wide default set,
        # breaking `test_google_genai*.py`'s raw-SDK tests. ADK's own tests
        # (`tests/test_google_adk.py`) re-enable GOOGLE_ADK and disable
        # GOOGLE_GENAI for their own module.
        # Spans go to `exporter`, but `initialize` also builds a real OTLP log
        # exporter. Make it HTTP to a closed local port: a gRPC channel's poller
        # makes every later `fork()` print "FD from fork parent still in poll
        # list" to the child's stderr (breaking stream assertions in the relay
        # tests), and no test should send logs to api.lmnr.ai. It is then
        # removed (below).
        Laminar.initialize(
            project_api_key="test_key",
            base_url="http://127.0.0.1",
            http_port=9,
            force_http=True,
            disable_batch=True,
            disabled_instruments={
                Instruments.PYDANTIC_AI,
                Instruments.GOOGLE_ADK,
            },
        )

    # No test reads exported logs, and the log processor's thread sending them
    # over HTTP (requests -> `http.client`) is what leaked VCR patches: under a
    # cassette its connection runs vcrpy's `force_reset()`, which can put a
    # closed cassette's patches back (tests/AGENTS.md, "VCR patches that
    # outlive their cassette"). Local-only mode runs without one too.
    # TODO(vcrpy 10): temporary workaround for vcrpy 9's cross-thread
    # `force_reset()` race; remove this block when bumping vcrpy to 10.
    wrapper = get_tracer_wrapper()
    assert wrapper is not None
    if wrapper.log_processor is not None:
        _detach_log_processor(wrapper.logger_provider, wrapper.log_processor)
        wrapper.log_processor.shutdown()
        wrapper.log_processor = None

    return exporter


@pytest.fixture
def laminar_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore every `Laminar` class attribute (`_Laminar__*`: initialized flag,
    key, URLs, global metadata, debug exit hook) after the test. Use it in any
    test that calls `Laminar.initialize` or sets that state directly: the
    session fixture initialized Laminar once, and later tests see its state."""
    for name in [n for n in vars(Laminar) if n.startswith("_Laminar__")]:
        monkeypatch.setattr(Laminar, name, vars(Laminar)[name])


@pytest.fixture
def isolated_eval_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Undo what loading an `eval.py` from `tmp_path` leaves behind: its evals
    root on `sys.path`, its modules (`eval.py`, `_shared.*`) in `sys.modules`
    and `lmnr.evals.runner`'s cache. Another test's evals root has its own
    `_shared`, and stale path entries slow every later import."""
    from lmnr.evals import runner

    monkeypatch.setattr(runner, "_modules", {})
    saved_path = list(sys.path)
    yield
    sys.path[:] = saved_path
    # String prefixes: resolving every module's path takes ~0.3 s per test.
    roots = tuple({str(tmp_path), str(tmp_path.resolve())})
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if isinstance(file, str) and file.startswith(roots):
            del sys.modules[name]


@pytest.fixture
def sync_client() -> Generator[LaminarClient, None, None]:
    client = LaminarClient(project_api_key="test-123")
    yield client
    client.close()


@pytest.fixture
def async_client() -> Generator[AsyncLaminarClient, None, None]:
    client = AsyncLaminarClient(project_api_key="test-123")
    yield client
    asyncio.run(client.close())


@pytest.fixture(scope="function", autouse=True)
def clear_span_exporter(span_exporter: InMemorySpanExporter):
    # Clear before test
    span_exporter.clear()
    clear_tracing_state()

    # Clear OpenTelemetry context to ensure clean state between tests
    # This prevents spans from one test from becoming parents of spans in another test
    # Create a fresh empty context and attach it
    fresh_context = Context()
    token = context_api.attach(fresh_context)

    yield

    # Clear after test as well for good measure
    span_exporter.clear()
    clear_tracing_state()

    # Restore and create fresh context again
    try:
        context_api.detach(token)
    except Exception:
        print("Test warning: failed to detach context token on clearing span exporter")
    fresh_context = Context()
    _token = context_api.attach(fresh_context)


@pytest.fixture(scope="module")
def vcr_config():
    return {
        "filter_headers": [
            "authorization",
            "api-key",
            "x-goog-api-key",
            "x-api-key",
        ],
        "filter_query_parameters": ["key"],
    }
