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
        self._added: dict[int, dict[str, AttributeValue]] = {}

    @override
    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        try:
            shadow = ShadowSpan(span)
            self.lmnr_span_processor.on_start(cast(Span, cast(object, shadow)), parent_context)
            with self._lock:
                self._added[span.get_span_context().span_id] = shadow.added
        except Exception:
            logger.debug("openinference bridge failed to start a span", exc_info=True)

    @override
    def on_end(self, span: ReadableSpan) -> None:
        try:
            with self._lock:
                added = self._added.pop(span.context.span_id, None) if span.context else None
            # Started before the bridge was attached: Laminar has no path for it.
            if added is None:
                return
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
        # Arize's and Phoenix's providers shut every processor down when they
        # replace their default exporter, which must not reach Laminar's.
        return None

    @override
    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # The copies wait in Laminar's batch; `tracer_provider.force_flush()`
        # flushes them too.
        try:
            return self.lmnr_span_processor.force_flush(timeout_millis)
        except Exception:
            logger.debug("openinference bridge failed to flush", exc_info=True)
            return False


__all__ = ["OpenInferenceBridgeSpanProcessor"]
