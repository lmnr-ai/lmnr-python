from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, cast

from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_RESPONSE_ID,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace.span import Span
from opentelemetry.trace.status import Status, StatusCode
from typing_extensions import override
from wrapt import ObjectProxy

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.event_models import (
    AnthropicUsage,
    CompleteResponse,
    StreamUsage,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.span_utils import (
    set_streaming_response_attributes,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import (
    dont_throw,
    set_span_attribute,
)
from lmnr.opentelemetry_lib.tracing.context import get_event_attributes_from_context
from lmnr.sdk.log import get_default_logger
from lmnr.sdk.utils import json_dumps

# Annotation-only: `anthropic` may be missing or older than these names.
if TYPE_CHECKING:
    from anthropic.lib.streaming import (
        AsyncMessageStream,
        AsyncMessageStreamManager,
        MessageStream,
        MessageStreamManager,
        ParsedMessageStreamEvent,
    )

    _StreamProxyBase = ObjectProxy[Any]
else:
    # wrapt 1.x proxies are not subscriptable at runtime
    _StreamProxyBase = ObjectProxy

logger = get_default_logger(__name__)


def record_span_error(span: Span, e: BaseException) -> None:
    """End the call's span as failed; the caller re-raises."""
    if not span.is_recording():
        return
    set_span_attribute(span, ERROR_TYPE, e.__class__.__name__)
    span.record_exception(e, attributes=get_event_attributes_from_context())
    span.set_status(Status(StatusCode.ERROR, str(e)))
    span.end()


def _new_complete_response() -> CompleteResponse:
    return {
        "events": [],
        "model": "",
        "usage": {},
        "id": "",
        "service_tier": None,
    }


@dont_throw
def _process_response_item(
    item: Any,
    complete_response: CompleteResponse,
):
    if item.type == "message_start":
        complete_response["model"] = item.message.model
        usage = cast(StreamUsage, cast(object, dict(item.message.usage)))
        complete_response["usage"] = usage
        complete_response["service_tier"] = usage.get("service_tier") or None
        complete_response["id"] = item.message.id
    elif item.type == "content_block_start":
        index = item.index
        if len(complete_response.get("events")) <= index:
            complete_response["events"].append(
                {"index": index, "text": "", "type": item.content_block.type}
            )
            if item.content_block.type == "tool_use":
                complete_response["events"][index]["id"] = item.content_block.id
                complete_response["events"][index]["name"] = item.content_block.name
                complete_response["events"][index]["input"] = ""

    elif item.type == "content_block_delta":
        index = item.index
        if item.delta.type == "thinking_delta":
            complete_response["events"][index]["text"] += item.delta.thinking or ""
        elif item.delta.type == "text_delta":
            complete_response["events"][index]["text"] += item.delta.text or ""
        elif item.delta.type == "input_json_delta":
            complete_response["events"][index]["input"] += item.delta.partial_json
    elif item.type == "message_delta":
        for event in complete_response.get("events", []):
            event["finish_reason"] = item.delta.stop_reason
        if item.usage:
            # message_delta usage values are cumulative (per Anthropic docs),
            # so we update/replace rather than add to existing values.
            # Filter out None values to avoid overwriting message_start data
            # (e.g. cache_creation_input_tokens) with None from message_delta.
            usage_update = {k: v for k, v in dict(item.usage).items() if v is not None}
            complete_response["usage"].update(cast(StreamUsage, cast(object, usage_update)))
    elif item.type in ["message_stop", "message_start"]:
        # raw stream returns the service_tier in the message_start event
        # messages.stream returns the service_tier in the message_stop event.
        # The raw stream's message_stop event has no `message`.
        message = getattr(item, "message", None)
        if message is not None:
            usage = dict(message.usage or {})
            complete_response["service_tier"] = usage.get("service_tier")


def _set_token_usage(
    span: Span,
    complete_response: CompleteResponse,
    prompt_tokens: int,
    completion_tokens: int,
):
    cache_read_tokens = complete_response.get("usage", {}).get("cache_read_input_tokens", 0) or 0
    cache_creation_tokens = (
        complete_response.get("usage", {}).get("cache_creation_input_tokens", 0) or 0
    )

    input_tokens = prompt_tokens + cache_read_tokens + cache_creation_tokens

    set_span_attribute(span, GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    set_span_attribute(span, GEN_AI_USAGE_OUTPUT_TOKENS, completion_tokens)

    set_span_attribute(span, GEN_AI_RESPONSE_MODEL, complete_response.get("model"))
    set_span_attribute(span, "gen_ai.usage.cache_read.input_tokens", cache_read_tokens)
    set_span_attribute(
        span,
        "gen_ai.usage.cache_write.input_tokens",
        cache_creation_tokens,
    )


def _handle_streaming_response(
    span: Span, complete_response: CompleteResponse, record_raw_response: bool = False
):
    if not span.is_recording():
        return
    result = set_streaming_response_attributes(span, complete_response.get("events"))

    if record_raw_response and result:
        try:
            # Enrich the result with static attributes
            result["id"] = complete_response.get("id")
            result["model"] = complete_response.get("model")
            result["type"] = "message"
            result["usage"] = cast(
                AnthropicUsage,
                cast(
                    object,
                    complete_response.get("usage") or {"input_tokens": 0, "output_tokens": 0},
                ),
            )

            set_span_attribute(span, "lmnr.sdk.raw.response", json_dumps(dict(result)))
        except Exception:
            logger.debug("Failed to record raw response", exc_info=True)


def _finish_stream(
    span: Span,
    complete_response: CompleteResponse,
    record_raw_response: bool,
    error: BaseException | None = None,
) -> None:
    """Set what was accumulated so far and end the span (no-op if already ended).

    With `error`, the span ends as failed, keeping the partial response.
    """
    if not span.is_recording():
        return
    set_span_attribute(span, GEN_AI_RESPONSE_ID, complete_response.get("id"))
    set_span_attribute(
        span,
        "anthropic.response.service_tier",
        complete_response.get("service_tier"),
    )

    try:
        usage = complete_response.get("usage")
        prompt_tokens = (usage.get("input_tokens", 0) or 0) if usage else 0
        completion_tokens = (usage.get("output_tokens", 0) or 0) if usage else 0

        _set_token_usage(
            span,
            complete_response,
            prompt_tokens,
            completion_tokens,
        )
    except Exception:
        logger.warning("Failed to set token usage", exc_info=True)

    _handle_streaming_response(span, complete_response, record_raw_response)

    if error is not None:
        record_span_error(span, error)
    elif span.is_recording():
        span.set_status(Status(StatusCode.OK))
        span.end()


@dont_throw
def build_from_streaming_response(
    span: Span,
    response: Iterator[ParsedMessageStreamEvent],
    _instance: Any,
    _kwargs: dict[str, Any],
    record_raw_response: bool = False,
) -> Generator[ParsedMessageStreamEvent]:
    complete_response = _new_complete_response()

    error: BaseException | None = None
    try:
        for item in response:
            _process_response_item(item, complete_response)
            yield item
    except GeneratorExit:
        # The stream was closed early, which is not a failure.
        raise
    except BaseException as e:
        error = e
        raise
    finally:
        _finish_stream(span, complete_response, record_raw_response, error)


@dont_throw
async def abuild_from_streaming_response(
    span: Span,
    response: AsyncIterator[ParsedMessageStreamEvent],
    _instance: Any,
    _kwargs: dict[str, Any],
    record_raw_response: bool = False,
) -> AsyncGenerator[ParsedMessageStreamEvent]:
    complete_response = _new_complete_response()
    error: BaseException | None = None
    try:
        async for item in response:
            _process_response_item(item, complete_response)
            yield item
    except GeneratorExit:
        # The stream was closed early, which is not a failure.
        raise
    except BaseException as e:
        error = e
        raise
    finally:
        _finish_stream(span, complete_response, record_raw_response, error)


class WrappedMessageStreamManager:
    """Wrapper for MessageStreamManager that handles instrumentation"""

    def __init__(
        self,
        stream_manager: MessageStreamManager,
        span: Span,
        instance: Any,
        kwargs: dict[str, Any],
        record_raw_response: bool = False,
    ):
        self._stream_manager: MessageStreamManager = stream_manager
        self._span: Span = span
        self._instance: Any = instance
        self._kwargs: dict[str, Any] = kwargs
        self._record_raw_response: bool = record_raw_response

    def __enter__(self) -> MessageStream:
        try:
            stream = self._stream_manager.__enter__()
        except Exception as e:
            record_span_error(self._span, e)
            raise
        # Hand back the SDK's own `MessageStream`: `text_stream`,
        # `get_final_message`, `until_done` and plain iteration all drain its
        # `_iterator`, so recording from there sees every event once.
        iterator = getattr(stream, "_iterator", None)
        if iterator is not None:
            stream._iterator = build_from_streaming_response(  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
                self._span,
                iterator,
                self._instance,
                self._kwargs,
                record_raw_response=self._record_raw_response,
            )
        return stream

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ):
        _end_unfinished_stream_span(self._span, exc_val)
        return self._stream_manager.__exit__(exc_type, exc_val, exc_tb)


class WrappedAsyncMessageStreamManager:
    """Wrapper for AsyncMessageStreamManager that handles instrumentation"""

    def __init__(
        self,
        stream_manager: AsyncMessageStreamManager,
        span: Span,
        instance: Any,
        kwargs: dict[str, Any],
        record_raw_response: bool = False,
    ):
        self._stream_manager: AsyncMessageStreamManager = stream_manager
        self._span: Span = span
        self._instance: Any = instance
        self._kwargs: dict[str, Any] = kwargs
        self._record_raw_response: bool = record_raw_response

    async def __aenter__(self) -> AsyncMessageStream:
        try:
            stream = await self._stream_manager.__aenter__()
        except Exception as e:
            record_span_error(self._span, e)
            raise
        # See `WrappedMessageStreamManager.__enter__`.
        iterator = getattr(stream, "_iterator", None)
        if iterator is not None:
            stream._iterator = abuild_from_streaming_response(  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
                self._span,
                iterator,
                self._instance,
                self._kwargs,
                record_raw_response=self._record_raw_response,
            )
        return stream

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ):
        _end_unfinished_stream_span(self._span, exc_val)
        return await self._stream_manager.__aexit__(exc_type, exc_val, exc_tb)


def _end_unfinished_stream_span(span: Span, exc_val: BaseException | None) -> None:
    """End a stream span whose stream was left before its last event."""
    if not span.is_recording():
        return
    if exc_val is not None:
        record_span_error(span, exc_val)
    else:
        span.end()


class InstrumentedStream(_StreamProxyBase):
    """Proxy over the SDK's `Stream` that iterates through the instrumented events.

    Keeps the rest of the `Stream` API (`with`, `close()`, `response`) working.
    """

    def __init__(self, stream: Any, span: Span, events: Generator[ParsedMessageStreamEvent]):
        super().__init__(stream)
        self._self_span: Span = span
        self._self_events: Generator[ParsedMessageStreamEvent] = events

    @override
    def __iter__(self) -> Self:
        return self

    def __next__(self) -> ParsedMessageStreamEvent:
        return next(self._self_events)

    @override
    def __enter__(self) -> Self:  # pyright: ignore[reportMissingSuperCall]
        return self

    @override
    def __exit__(  # pyright: ignore[reportMissingSuperCall]
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_val is not None:
            # Raise it inside the recording generator so the span keeps what was
            # received so far; ending the span first would drop that.
            try:
                _ = self._self_events.throw(exc_val)
            except BaseException as raised:
                if raised is not exc_val:
                    raise
            _end_unfinished_stream_span(self._self_span, exc_val)
        self.close()

    def close(self) -> None:
        self._self_events.close()
        # A stream closed before its first event never started the generator.
        _end_unfinished_stream_span(self._self_span, None)
        self.__wrapped__.close()


class InstrumentedAsyncStream(_StreamProxyBase):
    """Async counterpart of `InstrumentedStream` for the SDK's `AsyncStream`."""

    def __init__(self, stream: Any, span: Span, events: AsyncGenerator[ParsedMessageStreamEvent]):
        super().__init__(stream)
        self._self_span: Span = span
        self._self_events: AsyncGenerator[ParsedMessageStreamEvent] = events

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> ParsedMessageStreamEvent:
        return await anext(self._self_events)

    @override
    async def __aenter__(self) -> Self:
        return self

    @override
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_val is not None:
            # Raise it inside the recording generator so the span keeps what was
            # received so far; ending the span first would drop that.
            try:
                _ = await self._self_events.athrow(exc_val)
            except BaseException as raised:
                if raised is not exc_val:
                    raise
            _end_unfinished_stream_span(self._self_span, exc_val)
        await self.close()

    async def close(self) -> None:
        await self._self_events.aclose()
        # A stream closed before its first event never started the generator.
        _end_unfinished_stream_span(self._self_span, None)
        await self.__wrapped__.close()

    async def aclose(self) -> None:
        # The wrapper used to return a bare async generator; keep its `aclose()`.
        await self.close()


def wrap_stream(
    response: Any, span: Span, events: Generator[ParsedMessageStreamEvent] | None
) -> InstrumentedStream | Generator[ParsedMessageStreamEvent] | None:
    """Hand `events` back behind the SDK's `Stream` API when `response` is one."""
    try:
        from anthropic._streaming import Stream
    except ImportError:
        return events
    if events is not None and isinstance(response, Stream):
        return InstrumentedStream(response, span, events)
    return events


def wrap_async_stream(
    response: Any, span: Span, events: AsyncGenerator[ParsedMessageStreamEvent] | None
) -> InstrumentedAsyncStream | AsyncGenerator[ParsedMessageStreamEvent] | None:
    """Hand `events` back behind the SDK's `AsyncStream` API when `response` is one."""
    try:
        from anthropic._streaming import AsyncStream
    except ImportError:
        return events
    if events is not None and isinstance(response, AsyncStream):
        return InstrumentedAsyncStream(response, span, events)
    return events
