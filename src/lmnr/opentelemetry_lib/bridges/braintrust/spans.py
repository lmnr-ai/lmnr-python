"""Turns the rows Braintrust's background logger uploads into Laminar spans.

Braintrust writes a span as a series of partial rows (its start, each
`span.log(...)`, its end), merges the ones queued together and uploads them
to `/logs3` in batches. A long span can reach several batches. The recorder
merges every row of a span by `span_id` and emits one finished Laminar span
when the merged row has `metrics.end`; later rows for it (scores, feedback)
are ignored.

Ids: a span's Laminar span id is its Braintrust `span_id` when that is 16 hex
digits (Braintrust's OpenTelemetry-style ids, the default in current
versions), its trace id the `root_span_id` (32 hex digits). UUID ids (older
versions, `BRAINTRUST_LEGACY_IDS`) go through the same FNV-1a / UUID mapping
as the LangSmith bridge. A Braintrust root started under
a Laminar span joins that span's trace and nests under it.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags
from opentelemetry.util.types import AttributeValue

from lmnr.opentelemetry_lib.bridges.base import Bridge
from lmnr.opentelemetry_lib.bridges.braintrust.translate import (
    BRAINTRUST_METADATA,
    BRAINTRUST_SCORES,
    LLM_SPAN_TYPES,
    association_attributes,
    error_status_message,
    exception_attributes,
    input_attributes,
    llm_attributes,
    metrics_attributes,
    output_attributes,
    span_type,
    tool_attributes,
)
from lmnr.opentelemetry_lib.bridges.shared.ids import fnv1a_64, ids_path_entry
from lmnr.opentelemetry_lib.bridges.shared.spans import BridgeSpan
from lmnr.opentelemetry_lib.tracing import span_limits
from lmnr.opentelemetry_lib.tracing.attributes import (
    PARENT_SPAN_IDS_PATH,
    PARENT_SPAN_PATH,
    SPAN_BRIDGE_NAME,
    SPAN_BRIDGE_VERSION,
    SPAN_IDS_PATH,
    SPAN_PATH,
    SPAN_TYPE,
)
from lmnr.sdk.log import get_default_logger
from lmnr.sdk.utils import json_dumps

logger = get_default_logger(__name__)

# Where a span came from, to find it in Braintrust.
BRAINTRUST_ROW_ID = "braintrust.row.id"
BRAINTRUST_SPAN_ID = "braintrust.span.id"
BRAINTRUST_SPAN_TYPE = "braintrust.span.type"
# Set on a span that had not ended when Laminar shut down or the process
# exited; it ends then (`end_open_spans`).
BRAINTRUST_SPAN_INCOMPLETE = "braintrust.span.incomplete"

# Braintrust's row fields.
_IS_MERGE = "_is_merge"
_OBJECT_DELETE = "_object_delete"
# Project logs (what `init_logger` writes) have `log_id == "g"`; experiments
# (`init`, `Eval`) and datasets write other objects, which aren't bridged.
_PROJECT_LOGS_ID = "g"

# Open spans, and recently finished ones (for children that start after
# their parent ended, and late rows for an emitted span). Both bounded: a
# span whose end never comes is dropped when evicted, and counts as finished
# so its later rows are ignored. At shutdown and process exit, the spans still
# open are emitted as incomplete.
MAX_OPEN_SPANS = 10_000
MAX_FINISHED_SPANS = 10_000
# Laminar contexts captured where a span was logged, waiting for its rows.
MAX_PENDING_CONTEXTS = 10_000

_HEX_16 = re.compile(r"^[0-9a-fA-F]{16}$")
_HEX_32 = re.compile(r"^[0-9a-fA-F]{32}$")


def span_id_of(braintrust_span_id: str) -> int:
    """A Braintrust `span_id` as a 64-bit OTel span id: itself when it is 16
    hex digits, else its FNV-1a hash (UUID ids). Same as the TS SDK."""
    if _HEX_16.match(braintrust_span_id):
        return int(braintrust_span_id, 16) or 1
    return fnv1a_64(braintrust_span_id)


def trace_id_of(root_span_id: str) -> int:
    """A Braintrust `root_span_id` as a 128-bit OTel trace id: itself when it
    is 32 hex digits, a UUID as its 128 bits, else its FNV-1a hash."""
    if _HEX_32.match(root_span_id):
        return int(root_span_id, 16) or 1
    try:
        return uuid.UUID(root_span_id).int or 1
    except ValueError:
        return fnv1a_64(root_span_id)


def is_project_log(row: Mapping[str, Any]) -> bool:
    return row.get("log_id") == _PROJECT_LOGS_ID and bool(row.get("project_id"))


def _dict(value: Any) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def merge_row(into: dict[str, Any], row: Mapping[str, Any]) -> None:
    """Braintrust's merge of a partial row into the span's row: objects merge
    key by key, everything else is replaced."""
    for key, value in row.items():
        current = into.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged = dict(cast(dict[str, Any], current))
            merge_row(merged, cast(dict[str, Any], value))
            into[key] = merged
        else:
            into[key] = value


def _seconds_ns(value: Any) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value * 1_000_000_000)
    return None


def is_function_call_marker(row: Mapping[str, Any]) -> bool:
    """A tool span Braintrust's OpenAI wrapper logs for each `function_call`
    item a Responses call returns: the call the model asked for, which the
    app runs itself (its own traced tool, if any). It has no output, and the
    LLM span's output already holds the call, so it isn't bridged. Spans for
    tools the provider runs (web search, MCP, ...) have output and are, and
    so are failed calls (with an error)."""
    return (
        _dict(row.get("span_attributes")).get("type") == "tool"
        and _dict(row.get("metadata")).get("tool_type") == "function_call"
        and row.get("output") is None
        and row.get("error") is None
    )


def _name(row: Mapping[str, Any]) -> str:
    name = _dict(row.get("span_attributes")).get("name")
    return name if isinstance(name, str) and name else "span"


@dataclass
class _Node:
    """Where a span sits in Laminar's tree; what its children need."""

    trace_id: int
    span_id: int
    path: list[str]
    ids_path: list[str]


@dataclass
class _OpenSpan:
    node: _Node
    parent_span_id: int | None
    parent_path: list[str]
    parent_ids_path: list[str]
    context: Context
    is_root: bool
    row: dict[str, Any] = field(default_factory=dict)
    extra_attributes: dict[str, AttributeValue] = field(default_factory=dict)


class BraintrustSpanRecorder:
    """Merges each span's rows and emits one Laminar span when it ends."""

    def __init__(
        self,
        span_processor: SpanProcessor,
        tracer_provider: TracerProvider,
        bridge_version: str | None,
    ) -> None:
        self._span_processor: SpanProcessor = span_processor
        self._resource: Resource = tracer_provider.resource
        self._bridge_version: str | None = bridge_version
        self._scope: InstrumentationScope = InstrumentationScope("braintrust", bridge_version)
        self._lock: threading.Lock = threading.Lock()
        # Held while a row is merged and emitted, and while open spans are
        # ended, so a shutdown overlapping a flush can't emit a span twice
        # (incomplete, then complete). `_lock` alone guards the maps, which
        # `link_context` reads in the app's threads.
        self._rows_lock: threading.Lock = threading.Lock()
        # Set by `close()`, under `_rows_lock`: rows after it are ignored.
        self._closed: bool = False
        self._open: OrderedDict[str, _OpenSpan] = OrderedDict()
        self._finished: OrderedDict[str, _Node] = OrderedDict()
        self._contexts: OrderedDict[str, Context] = OrderedDict()

    # --- input ----------------------------------------------------------------

    def link_context(self, braintrust_span_id: str, context: Context) -> None:
        """The Laminar context where a span was first logged (in the caller's
        thread, before its rows reach the background logger)."""
        with self._lock:
            if (
                braintrust_span_id in self._contexts
                or braintrust_span_id in self._open
                or braintrust_span_id in self._finished
            ):
                return
            self._contexts[braintrust_span_id] = context
            if len(self._contexts) > MAX_PENDING_CONTEXTS:
                _ = self._contexts.popitem(last=False)

    def on_rows(self, rows: Iterable[Mapping[str, Any]]) -> None:
        """Rows of one flush, in Braintrust's order (a span's first row comes
        before its children's)."""
        for row in rows:
            try:
                with self._rows_lock:
                    self._on_row(row)
            except Exception:
                logger.debug("Braintrust bridge failed to read a row", exc_info=True)

    def _on_row(self, row: Mapping[str, Any]) -> None:
        span_id = row.get("span_id")
        if not isinstance(span_id, str) or not span_id or not is_project_log(row):
            return
        if row.get(_OBJECT_DELETE) or self._closed:
            return
        with self._lock:
            if span_id in self._finished:
                # Scores or feedback logged after the span ended.
                return
            open_span = self._open.get(span_id)
        if open_span is None:
            open_span = self._start(span_id, row)
            evicted: _OpenSpan | None = None
            with self._lock:
                self._open[span_id] = open_span
                if len(self._open) > MAX_OPEN_SPANS:
                    evicted_id, evicted = self._open.popitem(last=False)
                    # Its node stays, so a later row doesn't start it again
                    # from that row alone and its children still find it.
                    self._finish(evicted_id, evicted.node)
            if evicted is not None:
                logger.debug("Braintrust bridge: dropped a span that never ended")
        if row.get(_IS_MERGE) is False:
            # A full rewrite of the row.
            open_span.row = {}
        merge_row(open_span.row, row)
        if _dict(open_span.row.get("metrics")).get("end") is None:
            return
        with self._lock:
            _ = self._open.pop(span_id, None)
            self._finish(span_id, open_span.node)
        if is_function_call_marker(open_span.row):
            return
        self._emit(open_span)

    def _finish(self, span_id: str, node: _Node) -> None:
        self._finished[span_id] = node
        if len(self._finished) > MAX_FINISHED_SPANS:
            _ = self._finished.popitem(last=False)

    # --- tree -----------------------------------------------------------------

    def _node(self, span_id: str) -> _Node | None:
        with self._lock:
            open_span = self._open.get(span_id)
            if open_span is not None:
                return open_span.node
            return self._finished.get(span_id)

    def _start(self, span_id: str, row: Mapping[str, Any]) -> _OpenSpan:
        with self._lock:
            context = self._contexts.pop(span_id, None) or Context()
        parents = [p for p in cast(list[Any], row.get("span_parents") or []) if isinstance(p, str)]
        parent_id = parents[0] if parents else None
        root_span_id = row.get("root_span_id")
        root_span_id = root_span_id if isinstance(root_span_id, str) and root_span_id else span_id

        laminar_span = trace.get_current_span(context)
        laminar_context = laminar_span.get_span_context()
        laminar_attributes = cast(
            Mapping[str, Any], getattr(laminar_span, "attributes", None) or {}
        )

        def laminar_paths() -> tuple[list[str], list[str]]:
            return (
                [str(p) for p in laminar_attributes.get(SPAN_PATH) or ()],
                [str(p) for p in laminar_attributes.get(SPAN_IDS_PATH) or ()],
            )

        parent = self._node(parent_id) if parent_id else None
        parent_span_id: int | None
        if parent is not None:
            trace_id = parent.trace_id
            parent_span_id = parent.span_id
            parent_path, parent_ids_path = list(parent.path), list(parent.ids_path)
        elif parent_id:
            parent_span_id = span_id_of(parent_id)
            if laminar_context.is_valid and laminar_context.span_id == parent_span_id:
                # `BRAINTRUST_OTEL_COMPAT`: Braintrust took the active Laminar
                # span as its parent, and its trace id.
                trace_id = laminar_context.trace_id
                parent_path, parent_ids_path = laminar_paths()
            else:
                # A parent from another process (propagated with `span.export()`)
                # or one that started before the bridge was installed.
                trace_id = trace_id_of(root_span_id)
                parent_path, parent_ids_path = [], []
        elif laminar_context.is_valid:
            # A Braintrust trace started under a Laminar span joins its trace.
            trace_id = laminar_context.trace_id
            parent_span_id = laminar_context.span_id
            parent_path, parent_ids_path = laminar_paths()
        else:
            trace_id = trace_id_of(root_span_id)
            parent_span_id = None
            parent_path, parent_ids_path = [], []

        own_id = span_id_of(span_id)
        node = _Node(
            trace_id,
            own_id,
            [*parent_path, _name(row)],
            [*parent_ids_path, ids_path_entry(own_id)],
        )
        return _OpenSpan(
            node=node,
            parent_span_id=parent_span_id,
            parent_path=parent_path,
            parent_ids_path=parent_ids_path,
            context=context,
            is_root=not parents,
        )

    # --- output ---------------------------------------------------------------

    def end_open_spans(self) -> int:
        """Emit every span that hasn't ended, ending now and marked
        `braintrust.span.incomplete`. For shutdown and process exit, after
        which its end can't arrive. Latest first, so children end before
        their parents. Returns how many spans were emitted."""
        with self._rows_lock:
            return self._end_open_spans()

    def close(self) -> int:
        """`end_open_spans`, then ignore every row after it, so a flush on
        Braintrust's thread can't open a span that is never emitted. For
        `uninstall`; at exit, Braintrust's own flush may still finish spans."""
        with self._rows_lock:
            self._closed = True
            return self._end_open_spans()

    def _end_open_spans(self) -> int:
        with self._lock:
            spans = list(reversed(self._open.items()))
            self._open.clear()
            for span_id, open_span in spans:
                self._finish(span_id, open_span.node)
        emitted = 0
        for _span_id, open_span in spans:
            open_span.extra_attributes[BRAINTRUST_SPAN_INCOMPLETE] = True
            try:
                self._emit(open_span)
                emitted += 1
            except Exception:
                logger.debug("Braintrust bridge failed to record an open span", exc_info=True)
        return emitted

    def _attributes(self, open_span: _OpenSpan) -> dict[str, AttributeValue]:
        row = open_span.row
        span_attributes = _dict(row.get("span_attributes"))
        braintrust_type = span_attributes.get("type")
        metadata = _dict(row.get("metadata"))
        name = _name(row)
        is_llm = braintrust_type in LLM_SPAN_TYPES

        attributes: dict[str, AttributeValue] = {
            SPAN_TYPE: span_type(braintrust_type),
            SPAN_BRIDGE_NAME: Bridge.BRAINTRUST.value,
        }
        if self._bridge_version:
            attributes[SPAN_BRIDGE_VERSION] = self._bridge_version
        if isinstance(row.get("id"), str):
            attributes[BRAINTRUST_ROW_ID] = row["id"]
        if isinstance(row.get("span_id"), str):
            attributes[BRAINTRUST_SPAN_ID] = row["span_id"]
        if isinstance(braintrust_type, str):
            attributes[BRAINTRUST_SPAN_TYPE] = braintrust_type
        if open_span.parent_path:
            attributes[PARENT_SPAN_PATH] = open_span.parent_path
            attributes[PARENT_SPAN_IDS_PATH] = open_span.parent_ids_path

        attributes.update(input_attributes(braintrust_type, row.get("input"), metadata))
        attributes.update(output_attributes(braintrust_type, row.get("output")))
        attributes.update(tool_attributes(braintrust_type, name, metadata))
        if is_llm:
            llm, metadata = llm_attributes(metadata, row.get("output"))
            attributes.update(llm)
        attributes.update(metrics_attributes(_dict(row.get("metrics"))))
        # A root span's metadata is the trace's in Braintrust; an LLM span's
        # leftovers (`stream`, response fields) stay on the span.
        association, rest = association_attributes(
            metadata, row.get("tags"), trace_metadata=open_span.is_root and not is_llm
        )
        attributes.update(association)
        if rest:
            attributes[BRAINTRUST_METADATA] = json_dumps(rest)
        scores = row.get("scores")
        if isinstance(scores, dict) and scores:
            attributes[BRAINTRUST_SCORES] = json_dumps(scores)
        attributes.update(open_span.extra_attributes)
        return attributes

    def _emit(self, open_span: _OpenSpan) -> None:
        row = open_span.row
        node = open_span.node
        metrics = _dict(row.get("metrics"))
        start_ns = _seconds_ns(metrics.get("start")) or time.time_ns()
        end_ns = _seconds_ns(metrics.get("end")) or time.time_ns()
        parent = (
            SpanContext(
                trace_id=node.trace_id,
                span_id=open_span.parent_span_id,
                is_remote=False,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
            if open_span.parent_span_id is not None
            else None
        )
        span = BridgeSpan(
            name=_name(row),
            context=SpanContext(
                trace_id=node.trace_id,
                span_id=node.span_id,
                is_remote=False,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            ),
            parent=parent,
            resource=self._resource,
            attributes=self._attributes(open_span),
            span_processor=self._span_processor,
            kind=SpanKind.INTERNAL,
            instrumentation_scope=self._scope,
            limits=span_limits(),
        )
        # Laminar's `on_start` reads session / user / metadata set through
        # Laminar from the context the span was logged in.
        span.start(start_time=start_ns, parent_context=open_span.context)
        error = row.get("error")
        if error:
            # Laminar marks a span failed only by an `exception` event.
            span.add_event("exception", exception_attributes(error), timestamp=end_ns)
            span.set_status(Status(StatusCode.ERROR, error_status_message(error)))
        span.end(end_time=max(end_ns, start_ns))

    def clear(self) -> None:
        with self._lock:
            dropped = len(self._open)
            self._open.clear()
            self._finished.clear()
            self._contexts.clear()
        if dropped:
            logger.debug("Braintrust bridge: dropped %d spans that had not ended", dropped)


__all__ = ["BraintrustSpanRecorder", "is_project_log", "span_id_of", "trace_id_of"]
