"""Fixtures for the Braintrust bridge tests."""

from __future__ import annotations

import gzip
import json
import threading
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext
from typing_extensions import override

from lmnr.opentelemetry_lib.bridges import BridgeContext
from lmnr.opentelemetry_lib.bridges.braintrust import BraintrustBridge
from lmnr.opentelemetry_lib.tracing.processor import LaminarSpanProcessor

PROJECT_ID = "11111111-1111-1111-1111-111111111111"


class FakeBraintrust:
    """A local Braintrust API: answers login, project registration and
    `/version`, accepts uploads, and keeps every request."""

    def __init__(self, logs3_payload_max_bytes: int | None = None) -> None:
        self.requests: list[tuple[str, str, bytes]] = []
        self.logs3_payload_max_bytes: int | None = logs3_payload_max_bytes
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(length) if length else b""
                if body[:2] == b"\x1f\x8b":
                    body = gzip.decompress(body)
                fake.requests.append((self.command, self.path, body))
                self._answer(fake._response(self.path))

            def _answer(self, body: dict[str, Any]) -> None:
                out = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                _ = self.wfile.write(out)

            do_GET = do_POST = do_PUT = do_PATCH = _handle

            @override
            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server: ThreadingHTTPServer = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url: str = f"http://127.0.0.1:{self.server.server_address[1]}"
        # Polls every 10 ms: the default 0.5 s makes each `shutdown()` that slow.
        self._thread: threading.Thread = threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()

    def _response(self, path: str) -> dict[str, Any]:
        if "apikey/login" in path:
            return {
                "org_info": [
                    {
                        "id": "org1",
                        "name": "org",
                        "api_url": self.url,
                        "proxy_url": self.url,
                        "git_metadata": None,
                    }
                ]
            }
        if path.startswith("/logs3/overflow"):
            return {
                "method": "PUT",
                "signedUrl": f"{self.url}/object-store/logs3-overflow",
                "headers": {},
                "key": "logs3-overflow",
            }
        if path.startswith(("/logs3", "/object-store")):
            return {}
        if "experiment" in path:
            experiment = {
                "id": "22222222-2222-2222-2222-222222222222",
                "name": "e",
                "project_id": PROJECT_ID,
                "created": "2026-01-01T00:00:00Z",
            }
            return {**experiment, "project": {"id": PROJECT_ID, "name": "p"}}
        if "project" in path:
            project = {"id": PROJECT_ID, "name": "p", "org_id": "org1"}
            return {**project, "project": project}
        if "version" in path:
            return {"logs3_payload_max_bytes": self.logs3_payload_max_bytes}
        return {}

    def uploads(self) -> list[tuple[str, str, bytes]]:
        """The log upload requests (`/logs3`, overflow, object store)."""
        return [
            r
            for r in self.requests
            if r[1].startswith("/logs3") or r[1].startswith("/object-store")
        ]

    def rows(self) -> list[dict[str, Any]]:
        """Every row Braintrust uploaded, directly or through the overflow path."""
        rows: list[dict[str, Any]] = []
        for _method, path, body in self.uploads():
            if path == "/logs3" or path.startswith("/object-store"):
                payload = json.loads(body)
                if isinstance(payload.get("rows"), list):
                    rows.extend(payload["rows"])
        return rows

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Laminar:
    """Laminar's side of the bridge: its span processor and what it exported."""

    def __init__(self) -> None:
        self.exporter: InMemorySpanExporter = InMemorySpanExporter()
        self.processor: LaminarSpanProcessor = LaminarSpanProcessor(
            api_key="test", exporter=self.exporter, disable_batch=True
        )
        self.provider: TracerProvider = TracerProvider()
        self.provider.add_span_processor(self.processor)
        self.context: BridgeContext = BridgeContext(
            span_processor=self.processor, tracer_provider=self.provider
        )

    def spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    def span(self, name: str) -> ReadableSpan:
        matches = [s for s in self.spans() if s.name == name]
        assert len(matches) == 1, f"{name}: {[s.name for s in self.spans()]}"
        return matches[0]


def ids(span: Any) -> SpanContext:
    context = span.get_span_context()
    assert context is not None
    return context


def parent_id(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent is not None else None


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


@pytest.fixture
def laminar() -> Generator[Laminar, None, None]:
    lmnr = Laminar()
    yield lmnr
    lmnr.processor.shutdown()


@pytest.fixture
def bridge(laminar: Laminar) -> Generator[BraintrustBridge, None, None]:
    bridge = BraintrustBridge()
    assert bridge.install(laminar.context)
    yield bridge
    bridge.uninstall()


@pytest.fixture
def fake_braintrust() -> Generator[FakeBraintrust, None, None]:
    fake = FakeBraintrust()
    yield fake
    fake.close()


def new_logger(fake: FakeBraintrust) -> Any:
    """A Braintrust logger on fresh global state, logged in to `fake`.
    Braintrust reads `BRAINTRUST_OTEL_COMPAT` when its state is created."""
    import braintrust
    from braintrust.logger import _internal_reset_global_state

    _internal_reset_global_state()
    return braintrust.init_logger(project="p", api_key="sk-test", app_url=fake.url)


@pytest.fixture
def bt_logger(fake_braintrust: FakeBraintrust) -> Generator[Any, None, None]:
    logger = new_logger(fake_braintrust)
    yield logger
    logger.flush()
