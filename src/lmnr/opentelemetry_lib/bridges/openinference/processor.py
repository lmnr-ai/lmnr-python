"""The span processor the bridge adds to the provider openinference emits to.

It never writes to the provider's spans: Laminar's `on_start` stamps go into
a side table (`ShadowSpan`), and `on_end` hands Laminar's processor a copy
with those stamps plus the openinference -> Laminar translation. Arize /
Phoenix (or any other exporter on the provider) export the spans unchanged.
"""

from __future__ import annotations

from threading import Lock
from typing import cast

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.util.types import AttributeValue
from typing_extensions import override

from lmnr.opentelemetry_lib.bridges.base import Bridge
from lmnr.opentelemetry_lib.bridges.openinference.translate import (
    error_event,
    translate_attributes,
)
from lmnr.opentelemetry_lib.bridges.shared.spans import ShadowSpan, copy_span
from lmnr.opentelemetry_lib.tracing.attributes import SPAN_BRIDGE_NAME, SPAN_BRIDGE_VERSION
from lmnr.sdk.log import get_default_logger

logger = get_default_logger(__name__)


class OpenInferenceBridgeSpanProcessor(SpanProcessor):
    """Feeds Laminar's span processor a translated copy of every span that
    ends on the provider it is attached to. One instance serves every
    provider, so Laminar's span-path bookkeeping sees all bridged spans."""

    def __init__(self, lmnr_span_processor: SpanProcessor, bridge_version: str | None) -> None:
        self.lmnr_span_processor: SpanProcessor = lmnr_span_processor
        self._bridge_version: str | None = bridge_version
        self._lock: Lock = Lock()
        # Spans Laminar's `on_start` ran for, until their copy is forwarded:
        # the span and Laminar's stamps for it. Keeping the span lets
        # `forward_ended` catch the ones whose `on_end` never reached us.
        self._open: dict[int, tuple[ReadableSpan, dict[str, AttributeValue]]] = {}

    @override
    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        try:
            shadow = ShadowSpan(span)
            self.lmnr_span_processor.on_start(cast(Span, cast(object, shadow)), parent_context)
            with self._lock:
                self._open[span.get_span_context().span_id] = (span, shadow.added)
        except Exception:
            logger.debug("openinference bridge failed to start a span", exc_info=True)

    @override
    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            entry = self._open.pop(span.context.span_id, None) if span.context else None
        # Started before the bridge was attached: Laminar has no path for it.
        if entry is not None:
            self._forward(span, entry[1])

    def forward_ended(self) -> None:
        """Forward the copies of spans that ended while the bridge processor
        was off their provider. Arize's `add_span_processor` empties the
        provider's processor list in place when it replaces its default
        exporter; a span open at that moment keeps that list, so its `on_end`
        reaches us only if the bridge re-attached before it ended. Called on
        re-attach, flush, shutdown and uninstall."""
        with self._lock:
            ended = [
                (span_id, entry)
                for span_id, entry in self._open.items()
                if entry[0].end_time is not None
            ]
            for span_id, _ in ended:
                del self._open[span_id]
        for _, (span, added) in ended:
            self._forward(span, added)

    def _forward(self, span: ReadableSpan, added: dict[str, AttributeValue]) -> None:
        try:
            attributes: dict[str, AttributeValue] = {**(span.attributes or {}), **added}
            for key, value in translate_attributes(dict(span.attributes or {})).items():
                if value is None:
                    _ = attributes.pop(key, None)
                else:
                    attributes[key] = value
            attributes[SPAN_BRIDGE_NAME] = Bridge.OPENINFERENCE.value
            if self._bridge_version:
                attributes[SPAN_BRIDGE_VERSION] = self._bridge_version
            events = list(span.events)
            if (event := error_event(span)) is not None:
                events.append(event)
            self.lmnr_span_processor.on_end(copy_span(span, attributes, events))
        except Exception:
            logger.debug("openinference bridge failed to forward a span", exc_info=True)

    @override
    def shutdown(self) -> None:
        # Laminar's processor is Laminar's to shut down (`Laminar.shutdown`).
        # Arize's provider shuts every processor down when it replaces its
        # default exporter, which must not reach Laminar's.
        self.forward_ended()

    @override
    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # The copies wait in Laminar's batch; `tracer_provider.force_flush()`
        # flushes them too.
        self.forward_ended()
        try:
            return self.lmnr_span_processor.force_flush(timeout_millis)
        except Exception:
            logger.debug("openinference bridge failed to flush", exc_info=True)
            return False


__all__ = ["OpenInferenceBridgeSpanProcessor"]
