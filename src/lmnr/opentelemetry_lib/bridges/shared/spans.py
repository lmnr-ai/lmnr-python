"""Spans a bridge builds or copies, rather than the source SDK's own."""

from __future__ import annotations

from collections.abc import Sequence
from threading import Lock
from typing import Any

from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace import Span as SDKSpan
from opentelemetry.util.types import AttributeValue

from lmnr.sdk.log import get_default_logger

logger = get_default_logger(__name__)


class BridgeSpan(SDKSpan):
    """A span built from a finished source-SDK record. The SDK only lets
    subclasses of `Span` be constructed directly; tracers can't take explicit
    ids."""


class ShadowSpan:
    """Stands in for a live source-SDK span in Laminar's `on_start`.

    Reads go to the real span with the shadow's own writes on top; writes stay
    in `added`, so the real span (which the source SDK exports) is never
    touched.
    """

    def __init__(self, span: Span) -> None:
        self._span: Span = span
        self.added: dict[str, AttributeValue] = {}

    @property
    def attributes(self) -> dict[str, AttributeValue]:
        return {**(self._span.attributes or {}), **self.added}

    def set_attribute(self, key: str, value: AttributeValue) -> None:
        self.added[key] = value

    def set_attributes(self, attributes: dict[str, AttributeValue]) -> None:
        self.added.update(attributes)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._span, name)


def copy_span(
    span: ReadableSpan, attributes: dict[str, AttributeValue], events: Sequence[Event]
) -> ReadableSpan:
    """Laminar's copy of a finished source-SDK span, with its own attributes
    and events. The span itself is left as the source SDK exports it."""
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def remove_from_multi_span_processor(active: object, processor: SpanProcessor) -> bool:
    """Remove `processor` from a provider's multi span processor
    (`provider._active_span_processor`). The SDK has no public API for this,
    so it rewrites the private `_span_processors` tuple under its lock. Every
    branch logs at debug level, since each one depends on OTel SDK internals
    that may change."""
    lock: Lock | None = getattr(active, "_lock", None)
    current: tuple[SpanProcessor, ...] | None = getattr(active, "_span_processors", None)
    if current is None:
        logger.debug("Not removing the bridge processor: %r has no _span_processors", type(active))
        return False
    try:
        filtered = tuple(p for p in current if p is not processor)
        if len(filtered) == len(current):
            logger.debug("Not removing the bridge processor: it is not on %r", active)
            return False
        if lock is not None:
            with lock:
                setattr(active, "_span_processors", filtered)  # noqa: B010
        else:
            logger.debug("Removing the bridge processor from %r without a lock", active)
            setattr(active, "_span_processors", filtered)  # noqa: B010
    except Exception:
        logger.debug("Could not remove the bridge processor from %r", active, exc_info=True)
        return False
    return True
