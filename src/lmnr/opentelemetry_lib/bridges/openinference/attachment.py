"""Finds the tracer providers openinference emits to and attaches the bridge
processor to them.

Every openinference span goes through an `OITracer`: instrumentors wrap their
tracer in one, and `openinference.instrumentation.TracerProvider` (the base of
`arize.otel.TracerProvider` and `phoenix.otel.TracerProvider`) returns one
from `get_tracer`, so manual spans on an Arize / Phoenix provider do too. The
bridge wraps `OITracer.start_span` / `start_as_current_span` and, before each
span starts, makes sure the bridge processor is on the multi span processor of
the SDK tracer underneath. That covers the global provider and explicitly
passed ones alike, whenever they were created.

The check runs on every span, so it heals: Arize's provider drops every
processor (ours included) when `add_span_processor` replaces its default
exporter, and the next openinference span puts ours back. Spans that ended in
between are forwarded then (`OpenInferenceBridgeSpanProcessor.forward_ended`).
"""

from __future__ import annotations

import functools
import weakref
from collections.abc import Callable
from threading import Lock
from typing import Any

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import ProxyTracer

from lmnr.opentelemetry_lib.bridges.openinference.processor import (
    OpenInferenceBridgeSpanProcessor,
)
from lmnr.opentelemetry_lib.bridges.shared.spans import remove_from_multi_span_processor
from lmnr.sdk.log import get_default_logger

logger = get_default_logger(__name__)

_PATCHED_METHODS = ("start_span", "start_as_current_span")
_BRIDGE_WRAPPER = "__lmnr_openinference_bridge__"


def _sdk_tracer(tracer: Any) -> Any:
    """The SDK tracer under an `OITracer`, through an OTel `ProxyTracer` (an
    instrumentor that got its tracer before the global provider was set)."""
    inner = getattr(tracer, "__wrapped__", None)
    if isinstance(inner, ProxyTracer):
        # Resolves to the global provider's tracer once one is set.
        inner = getattr(inner, "_tracer", None)
    return inner


class OITracerAttachment:
    """Owns the `OITracer` patch and the multi span processors the bridge
    processor was added to, so `uninstall` undoes exactly that."""

    def __init__(
        self, processor: OpenInferenceBridgeSpanProcessor, laminar_provider: TracerProvider
    ) -> None:
        self.processor: OpenInferenceBridgeSpanProcessor = processor
        # Never attach to Laminar's own provider (an instrumentor given it).
        self._laminar_active: Any = getattr(laminar_provider, "_active_span_processor", None)
        self._lock: Lock = Lock()
        self._attached: weakref.WeakSet[Any] = weakref.WeakSet()
        self._originals: dict[str, Callable[..., Any]] = {}
        self._oitracer: type | None = None

    def ensure_attached(self, tracer: Any) -> None:
        """Put the bridge processor on the provider behind `tracer` (an
        `OITracer`) unless it is already there. Never raises."""
        try:
            active = getattr(_sdk_tracer(tracer), "span_processor", None)
            if active is None or active is self._laminar_active:
                return
            current = getattr(active, "_span_processors", None)
            if not isinstance(current, tuple) or self.processor in current:
                return
            add = getattr(active, "add_span_processor", None)
            if not callable(add):
                return
            with self._lock:
                if self.processor in getattr(active, "_span_processors", ()):
                    return
                # The multi span processor's public method, not the
                # provider's: Arize's and Phoenix's `add_span_processor`
                # would drop their default exporter.
                _ = add(self.processor)
                self._attached.add(active)
            logger.debug("openinference bridge attached to %r", active)
            # A re-attach after Arize's wipe: spans that ended while we were
            # off the provider never reached `on_end`.
            self.processor.forward_ended()
        except Exception:
            logger.debug("openinference bridge failed to attach", exc_info=True)

    def patch(self) -> bool:
        try:
            from openinference.instrumentation import OITracer
        except Exception:
            logger.debug("openinference.instrumentation.OITracer is not importable", exc_info=True)
            return False
        for name in _PATCHED_METHODS:
            original = getattr(OITracer, name, None)
            if not callable(original):
                continue
            self._originals[name] = original
            setattr(OITracer, name, self._wrap(original))
        self._oitracer = OITracer
        return bool(self._originals)

    def _wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        attachment = self

        @functools.wraps(original)
        def wrapper(tracer: Any, *args: Any, **kwargs: Any) -> Any:
            attachment.ensure_attached(tracer)
            return original(tracer, *args, **kwargs)

        setattr(wrapper, _BRIDGE_WRAPPER, True)
        return wrapper

    def unpatch(self) -> None:
        oitracer = self._oitracer
        if oitracer is not None:
            for name, original in self._originals.items():
                current = oitracer.__dict__.get(name)
                # Only undo our own wrapper; someone may have wrapped it since.
                if getattr(current, _BRIDGE_WRAPPER, False):
                    setattr(oitracer, name, original)
                else:
                    logger.debug("OITracer.%s was re-wrapped; leaving it", name)
        self._originals = {}
        self._oitracer = None

    def detach_all(self) -> None:
        self.processor.forward_ended()
        with self._lock:
            attached = list(self._attached)
            self._attached = weakref.WeakSet()
        for active in attached:
            _ = remove_from_multi_span_processor(active, self.processor)


__all__ = ["OITracerAttachment"]
