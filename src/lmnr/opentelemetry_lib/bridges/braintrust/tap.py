"""Where the bridge listens to the Braintrust SDK.

Braintrust isn't OpenTelemetry-based: every span (`@traced`, `start_span`,
`wrap_openai` / `wrap_anthropic`, `auto_instrument()`, `logger.log`) is
written as rows that the process-wide `_HTTPBackgroundLogger` queues and
uploads to Braintrust's `/logs3` endpoint from a background thread. The bridge
hooks two of its methods and nothing else:

- `log(*records)`, called in the caller's thread as a span writes a row. The
  rows are lazy (computed at flush), so the tap only remembers the Laminar
  context each record was logged in, keyed by the record object.
- `_unwrap_lazy_values(records)`, called once per flush on Braintrust's flush
  thread. It returns the rows as Braintrust is about to serialize them:
  merged per span, after the masking function and span customizers, in
  order. The tap reads them after it returns, links each span to the context
  of its first record, and hands the rows to the recorder.

Braintrust's rows are never changed: the tap reads a JSON copy, and the
upload (direct, batched in parallel, or through the overflow path for large
payloads) happens after it, untouched.

With `BRAINTRUST_OTEL_COMPAT`, Braintrust reads the current span from the
global OpenTelemetry context and treats any span object with a `span_id`
attribute as one of its own. Laminar's `LaminarSpan` has a public
`span_id()` method, so `@traced` inside `@observe` crashed in Braintrust's
code (`'LaminarSpan' object has no attribute 'start_span'`). The tap hands
Braintrust the plain OpenTelemetry span inside a `LaminarSpan` instead, which
Braintrust parents to correctly.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import threading
import weakref
from collections.abc import Callable
from typing import Any, cast

import orjson
from opentelemetry.context import Context

from lmnr.opentelemetry_lib.bridges.braintrust.spans import BraintrustSpanRecorder
from lmnr.opentelemetry_lib.tracing.context import get_current_context
from lmnr.opentelemetry_lib.tracing.span import LaminarSpan
from lmnr.sdk.log import get_default_logger
from lmnr.sdk.utils import json_dumps

logger = get_default_logger(__name__)

_TRUE = ("1", "true", "yes", "on")


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _snapshot_dumps() -> Callable[[Any], str]:
    """Braintrust's own serializer (so Laminar gets the values Braintrust
    uploads), or Laminar's when it moved."""
    try:
        from braintrust.bt_json import bt_dumps

        return cast(Callable[[Any], str], bt_dumps)
    except Exception:
        return json_dumps


def _rows(unwrapped: Any) -> list[Any]:
    """The rows in `_unwrap_lazy_values`'s result: `(rows, attachments)`,
    where rows is flat (0.10 - 0.47) or grouped into waves (0.3, 0.48+)."""
    if not isinstance(unwrapped, tuple) or not unwrapped:
        return []
    rows: list[Any] = []
    for item in cast(list[Any], unwrapped[0] or []):
        if isinstance(item, list):
            rows.extend(cast(list[Any], item))
        else:
            rows.append(item)
    return rows


def _resolved(record: Any) -> dict[str, Any] | None:
    """A lazy record's value if it was computed, without computing it."""
    if getattr(record, "has_succeeded", False) is not True:
        return None
    value = getattr(record, "value", None)
    return cast(dict[str, Any], value) if isinstance(value, dict) else None


class BraintrustTap:
    def __init__(self, recorder: BraintrustSpanRecorder) -> None:
        self._recorder: BraintrustSpanRecorder = recorder
        self._dumps: Callable[[Any], str] = _snapshot_dumps()
        # (class, attribute, our wrapper, what it replaced)
        self._patched: list[tuple[type, str, Callable[..., Any], Callable[..., Any]]] = []
        # Lazy record -> Laminar context it was logged in. Weak, so a record
        # Braintrust dropped (full queue) doesn't stay.
        self._record_contexts: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
        self._lock: threading.Lock = threading.Lock()
        # Background loggers that logged a record, to flush at process exit.
        self._loggers: weakref.WeakSet[Any] = weakref.WeakSet()
        self.active: bool = False

    # --- capture --------------------------------------------------------------

    def _on_log(self, background_logger: Any, records: tuple[Any, ...]) -> None:
        context = get_current_context()
        with self._lock:
            self._loggers.add(background_logger)
            for record in records:
                try:
                    self._record_contexts[record] = context
                except TypeError:
                    # Not weak-referenceable; this record just won't nest.
                    pass

    def _on_unwrapped(self, records: Any, unwrapped: Any) -> None:
        with self._lock:
            for record in cast(list[Any], list(records or ())):
                context = self._record_contexts.get(record)
                if context is None:
                    continue
                value = _resolved(record)
                span_id = value.get("span_id") if value is not None else None
                if isinstance(span_id, str):
                    self._recorder.link_context(span_id, cast(Context, context))
        rows = _rows(unwrapped)
        if not rows:
            return
        try:
            snapshot = orjson.loads(self._dumps(rows))
        except Exception:
            logger.debug("Braintrust bridge could not serialize rows", exc_info=True)
            return
        if isinstance(snapshot, list):
            self._recorder.on_rows(
                cast(dict[str, Any], row)
                for row in cast(list[Any], snapshot)
                if isinstance(row, dict)
            )

    def flush_loggers(self) -> None:
        """Flush Braintrust's background loggers, as Braintrust's own exit
        handler would (unless `BRAINTRUST_DISABLE_ATEXIT_FLUSH` is set), so
        their last rows reach the recorder before Laminar's exit flush. Its
        handler then finds the queue empty."""
        if _env_true("BRAINTRUST_DISABLE_ATEXIT_FLUSH"):
            return
        with self._lock:
            loggers = list(self._loggers)
        for background_logger in loggers:
            try:
                background_logger.flush()
            except Exception:
                logger.debug("Braintrust bridge could not flush Braintrust", exc_info=True)

    # --- wrappers -------------------------------------------------------------

    def _wrap_log(self, original: Callable[..., Any]) -> Callable[..., Any]:
        tap = self

        @functools.wraps(original)
        def wrapper(background_logger: Any, *records: Any, **kwargs: Any) -> Any:
            if tap.active:
                try:
                    tap._on_log(background_logger, records)
                except Exception:
                    logger.debug("Braintrust bridge failed to read a record", exc_info=True)
            return original(background_logger, *records, **kwargs)

        return wrapper

    def _wrap_unwrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        tap = self

        @functools.wraps(original)
        def wrapper(background_logger: Any, records: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(background_logger, records, *args, **kwargs)
            if tap.active:
                try:
                    tap._on_unwrapped(records, result)
                except Exception:
                    logger.debug("Braintrust bridge failed to read rows", exc_info=True)
            return result

        return wrapper

    def _wrap_current_span_info(self, original: Callable[..., Any]) -> Callable[..., Any]:
        tap = self

        @functools.wraps(original)
        def wrapper(context_manager: Any, *args: Any, **kwargs: Any) -> Any:
            info = original(context_manager, *args, **kwargs)
            span_object = getattr(info, "span_object", None)
            if (
                tap.active
                and isinstance(span_object, LaminarSpan)
                and dataclasses.is_dataclass(info)
                and not isinstance(info, type)
            ):
                return dataclasses.replace(info, span_object=span_object.span)
            return info

        return wrapper

    # --- install --------------------------------------------------------------

    def _patch(self, cls: type, name: str, wrap: Callable[..., Any]) -> bool:
        original = cls.__dict__.get(name)
        if not callable(original):
            return False
        original = cast(Callable[..., Any], original)
        wrapper = wrap(original)
        setattr(cls, name, wrapper)
        self._patched.append((cls, name, wrapper, original))
        return True

    def install(self) -> bool:
        from braintrust.logger import _HTTPBackgroundLogger

        if not callable(_HTTPBackgroundLogger.__dict__.get("_unwrap_lazy_values")):
            logger.warning(
                "The Braintrust bridge could not find braintrust's "
                + "_HTTPBackgroundLogger._unwrap_lazy_values; Braintrust spans "
                + "will not be sent to Laminar."
            )
            return False
        _ = self._patch(_HTTPBackgroundLogger, "_unwrap_lazy_values", self._wrap_unwrap)
        if not self._patch(_HTTPBackgroundLogger, "log", self._wrap_log):
            logger.warning(
                "The Braintrust bridge could not find braintrust's "
                + "_HTTPBackgroundLogger.log; Braintrust spans will be sent to Laminar "
                + "but not nested under Laminar spans."
            )
        # Only used with `BRAINTRUST_OTEL_COMPAT`, which Braintrust reads when
        # its state is created, possibly after this; inert otherwise.
        try:
            from braintrust.otel.context import ContextManager

            if not self._patch(
                ContextManager, "get_current_span_info", self._wrap_current_span_info
            ):
                logger.debug("Braintrust bridge: no OTel get_current_span_info to wrap")
        except Exception:
            logger.debug("Braintrust bridge: OTel context manager unavailable", exc_info=True)
        self.active = True
        return True

    def uninstall(self) -> None:
        # A wrapper someone else put on top of ours stays, and ours inside it
        # just calls through.
        self.active = False
        for cls, name, wrapper, original in self._patched:
            if cls.__dict__.get(name) is wrapper:
                setattr(cls, name, original)
            else:
                logger.debug("Braintrust bridge: %s.%s was re-wrapped", cls.__name__, name)
        self._patched.clear()
        with self._lock:
            self._record_contexts.clear()
        self._recorder.clear()


__all__ = ["BraintrustTap"]
