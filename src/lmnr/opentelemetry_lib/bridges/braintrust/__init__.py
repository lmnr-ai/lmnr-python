"""Braintrust -> Laminar bridge.

Braintrust's SDK isn't built on OpenTelemetry: it uploads span rows to
Braintrust's `/logs3` endpoint from a background logger. The bridge reads
those rows in process, where the background logger has merged and masked
them and is about to serialize them, and records each span as a Laminar span.
What Braintrust uploads is unchanged.

- `tap.py`: where and how the Braintrust SDK is hooked.
- `spans.py`: merging a span's rows into one Laminar span, ids and nesting.
- `translate.py`: pure row -> Laminar attribute conversions.
"""

from __future__ import annotations

import atexit

from packaging.version import InvalidVersion, Version
from typing_extensions import override

from lmnr.opentelemetry_lib.bridges.base import Bridge, BridgeContext, LaminarBridge
from lmnr.opentelemetry_lib.bridges.braintrust.spans import BraintrustSpanRecorder
from lmnr.opentelemetry_lib.bridges.braintrust.tap import BraintrustTap
from lmnr.opentelemetry_lib.tracing.instruments import Instruments
from lmnr.opentelemetry_lib.utils.package_check import get_package_version, is_package_installed
from lmnr.sdk.log import get_default_logger

logger = get_default_logger(__name__)

# The oldest release the bridge was tested with. The background logger
# methods the tap reads (`log`, `_unwrap_lazy_values`) are unchanged from it
# to 0.54.
MIN_BRAINTRUST_VERSION = "0.3.0"


def _braintrust_version() -> str | None:
    if not is_package_installed("braintrust"):
        return None
    return get_package_version("braintrust")


def _supported(version: str | None) -> bool:
    if version is None:
        return False
    try:
        return Version(version) >= Version(MIN_BRAINTRUST_VERSION)
    except InvalidVersion:
        return False


class BraintrustBridge(LaminarBridge):
    bridge: Bridge = Bridge.BRAINTRUST
    requirement: str = f"braintrust >= {MIN_BRAINTRUST_VERSION} (`pip install -U braintrust`)"
    # What Braintrust's wrappers and `auto_instrument()` record: provider SDK
    # calls, LangChain / LangGraph runs (its callback handler) and the agent
    # frameworks it integrates with. The langgraph instrumentation records no
    # spans, so it stays on.
    conflicting_instruments: frozenset[Instruments] = frozenset(
        {
            Instruments.ANTHROPIC,
            Instruments.CLAUDE_AGENT,
            Instruments.COHERE,
            Instruments.DEEPAGENTS,
            Instruments.GOOGLE_ADK,
            Instruments.GOOGLE_GENAI,
            Instruments.LANGCHAIN,
            Instruments.LITELLM,
            Instruments.MCP,
            Instruments.OPENAI,
            Instruments.OPENAI_AGENTS,
            Instruments.OPENROUTER,
            Instruments.PYDANTIC_AI,
            Instruments.TYPESAFE,
        }
    )
    # Braintrust's OpenTelemetry integration (`BraintrustSpanProcessor`,
    # `BRAINTRUST_OTEL_COMPAT`) uses the global tracer provider. If it were
    # Laminar's, Laminar's spans would be sent to Braintrust too.
    requires_private_tracer_provider: bool = True

    def __init__(self) -> None:
        self._tap: BraintrustTap | None = None
        self._recorder: BraintrustSpanRecorder | None = None

    @override
    def is_available(self) -> bool:
        return _supported(_braintrust_version())

    @property
    def installed(self) -> bool:
        return self._tap is not None

    @override
    def install(self, context: BridgeContext) -> bool:
        self.uninstall()
        version = _braintrust_version()
        if not _supported(version):
            logger.warning(
                "The Braintrust bridge needs braintrust >= %s (found %s); Braintrust spans "
                + "will not be sent to Laminar. Upgrade with `pip install -U braintrust`.",
                MIN_BRAINTRUST_VERSION,
                version or "none",
            )
            return False
        recorder = BraintrustSpanRecorder(
            context.span_processor, context.tracer_provider, bridge_version=version
        )
        tap = BraintrustTap(recorder)
        try:
            if not tap.install():
                tap.uninstall()
                return False
        except Exception:
            logger.warning("Failed to install the Braintrust bridge", exc_info=True)
            tap.uninstall()
            return False
        self._tap = tap
        self._recorder = recorder
        # Registered after Laminar's own exit handler, so it runs first (atexit
        # is last in, first out) and the spans it emits are flushed.
        _ = atexit.register(self._at_exit)
        return True

    def _at_exit(self) -> None:
        """Braintrust flushes its last rows from its own exit handler, which
        may run after Laminar's. Flush them now, then record the spans that
        never ended."""
        self._flush_braintrust()
        self._end_open_spans()

    def _flush_braintrust(self) -> None:
        """Deliver the rows still queued in Braintrust's background loggers to
        the recorder, while the tap is installed."""
        try:
            if self._tap is not None:
                self._tap.flush_loggers()
        except Exception:
            logger.debug("Braintrust bridge failed to flush Braintrust", exc_info=True)

    def _end_open_spans(self, close: bool = False) -> None:
        try:
            if self._recorder is not None:
                recorder = self._recorder
                ended = recorder.close() if close else recorder.end_open_spans()
                if ended:
                    logger.debug("Braintrust bridge: %d spans had not ended", ended)
        except Exception:
            logger.debug("Braintrust bridge failed to end open spans", exc_info=True)

    @override
    def uninstall(self) -> None:
        # `Laminar.shutdown()` uninstalls bridges before its final flush. Rows
        # still in Braintrust's queue can't reach the recorder once the tap is
        # gone, so flush them first, as at exit. Closing the recorder stops a
        # flush on Braintrust's thread before the tap is removed from adding
        # spans that would never be emitted.
        self._flush_braintrust()
        self._end_open_spans(close=True)
        atexit.unregister(self._at_exit)
        try:
            if self._tap is not None:
                self._tap.uninstall()
        except Exception:
            logger.debug("Failed to uninstall the Braintrust bridge", exc_info=True)
        finally:
            self._tap = None
            self._recorder = None


__all__ = ["BraintrustBridge"]
