"""OpenTelemetry Groq instrumentation"""

import asyncio
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Iterable,
    Sequence,
)
from importlib.metadata import version
from typing import Any, cast

from opentelemetry import context as context_api
from opentelemetry.trace import Span
from opentelemetry.trace.status import Status, StatusCode
from typing_extensions import TypeVar, override

from groq._streaming import AsyncStream, Stream
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.groq.span_utils import (
    StreamAccumulator,
    set_input_attributes,
    set_model_input_attributes,
    set_model_response_attributes,
    set_response_attributes,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.base_instrumentor import (
    BaseLaminarInstrumentor,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.types import (
    LaminarInstrumentationScopeAttributes,
    LaminarInstrumentorConfig,
    WrappedFunctionSpec,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import (
    dont_throw,
    safe_start_span,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.wrapper_helpers import (
    stamp_instrumentation_scope,
)
from lmnr.opentelemetry_lib.tracing.context import get_event_attributes_from_context
from lmnr.sdk.log import get_default_logger

logger = get_default_logger(__name__)

_instruments = ("groq >= 0.9.0",)

T = TypeVar("T")


def is_streaming_response(response: Any) -> bool:
    return isinstance(response, (Stream, AsyncStream))


def _create_stream_processor(
    response: Iterable[T],
    span: Span,
) -> Generator[T]:
    """Create a generator that processes a stream while collecting telemetry."""
    accumulator = StreamAccumulator()

    try:
        for chunk in response:
            try:
                accumulator.add(chunk)
            except Exception:
                logger.warning("Failed to process streaming chunk for groq span", exc_info=True)
            finally:
                yield chunk
    except Exception as e:
        # Iteration errors (SSE error events, a dropped connection) escape the
        # generator. The try around the call in `_wrap` never sees them, because
        # the body runs only when the caller iterates.
        _record_error(span, e)
        raise
    finally:
        _finish_stream(span, accumulator)


async def _create_async_stream_processor(
    response: AsyncIterable[T], span: Span
) -> AsyncGenerator[T]:
    """Create an async generator that processes a stream while collecting telemetry."""
    accumulator = StreamAccumulator()

    try:
        async for chunk in response:
            try:
                accumulator.add(chunk)
            except Exception:
                logger.warning(
                    "Failed to process streaming chunk for groq span",
                    exc_info=True,
                )
            finally:
                yield chunk
    except Exception as e:
        _record_error(span, e)
        raise
    finally:
        _finish_stream(span, accumulator)


def _finish_stream(span: Span, accumulator: StreamAccumulator):
    # Runs on exhaustion and when the consumer stops early (GeneratorExit), so
    # the span always ends; a no-op if `_record_error` already ended it.
    if not span.is_recording():
        return
    _handle_response(span, accumulator.response())
    span.set_status(Status(StatusCode.OK))
    span.end()


def _record_error(span: Span, error: BaseException):
    """End the span as failed; the caller re-raises."""
    if span.is_recording():
        span.set_attribute("error.type", type(error).__name__)
        span.record_exception(error, attributes=get_event_attributes_from_context())
        span.set_status(Status(StatusCode.ERROR, str(error)))
    span.end()


@dont_throw
def _handle_input(span: Span, kwargs: dict[str, Any]):
    set_model_input_attributes(span, kwargs)
    set_input_attributes(span, kwargs)


@dont_throw
def _handle_response(span: Span, response: Any):
    set_model_response_attributes(span, response)
    set_response_attributes(span, response)


def _wrap(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., T],
    _instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> T | Generator[T]:
    """Instruments and calls every function defined in WRAPPED_FUNCTIONS."""
    if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
        return wrapped(*args, **kwargs)

    name = to_wrap.get("span_name") or "groq.chat"
    span = safe_start_span(name=name, attributes={"gen_ai.system": "groq"}, span_type="LLM")
    if not span:
        logger.warning("Failed to start span for groq chat")
        return wrapped(*args, **kwargs)

    stamp_instrumentation_scope(span, to_wrap)
    _handle_input(span, kwargs)

    try:
        response = wrapped(*args, **kwargs)
    except Exception as e:
        _record_error(span, e)
        raise

    if is_streaming_response(response):
        try:
            return _create_stream_processor(cast(Iterable[Any], response), span)
        except Exception as ex:
            logger.warning("Failed to process streaming response for groq span", exc_info=True)
            span.record_exception(ex)
            span.set_status(Status(StatusCode.ERROR))
            span.end()
            raise
    elif response:
        try:
            _handle_response(span, response)

        except Exception:
            logger.warning("Failed to set response attributes for groq span", exc_info=True)

        if span.is_recording():
            span.set_status(Status(StatusCode.OK))
    span.end()
    return response


async def _awrap(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., Awaitable[T]],
    _instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> T | AsyncGenerator[T]:
    """Instruments and calls every function defined in WRAPPED_FUNCTIONS."""
    if context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY):
        return await wrapped(*args, **kwargs)

    name = to_wrap.get("span_name") or "groq.chat"
    span = safe_start_span(name=name, attributes={"gen_ai.system": "groq"}, span_type="LLM")
    if not span:
        logger.warning("Failed to start span for groq chat")
        return await wrapped(*args, **kwargs)

    stamp_instrumentation_scope(span, to_wrap)
    _handle_input(span, kwargs)

    try:
        response = await wrapped(*args, **kwargs)
    except asyncio.CancelledError:
        span.end()
        raise
    except Exception as e:
        _record_error(span, e)
        raise

    if is_streaming_response(response):
        try:
            return _create_async_stream_processor(cast(AsyncIterable[Any], response), span)
        except Exception as ex:
            logger.warning(
                "Failed to process streaming response for groq span",
                exc_info=True,
            )
            span.record_exception(ex)
            span.set_status(Status(StatusCode.ERROR))
            span.end()
            raise
    elif response:
        _handle_response(span, response)

        if span.is_recording():
            span.set_status(Status(StatusCode.OK))
    span.end()
    return response


WRAPPED_FUNCTIONS: list[WrappedFunctionSpec] = [
    WrappedFunctionSpec(
        package_name="groq.resources.chat.completions",
        object_name="Completions",
        method_name="create",
        span_name="groq.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="groq.resources.chat.completions",
        object_name="AsyncCompletions",
        method_name="create",
        span_name="groq.chat",
        is_async=True,
        wrapper_function=_awrap,
    ),
]


class GroqInstrumentor(BaseLaminarInstrumentor):
    """An instrumentor for Groq's client library."""

    _scope: LaminarInstrumentationScopeAttributes | None = None

    @override
    def __init__(self):
        super().__init__()
        self.instrumentor_config: LaminarInstrumentorConfig = LaminarInstrumentorConfig(
            wrapped_functions=[
                {**spec, "instrumentation_scope": self.instrumentation_scope()}
                for spec in WRAPPED_FUNCTIONS
            ]
        )

    @override
    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    @override
    def instrumentation_scope(self) -> LaminarInstrumentationScopeAttributes:
        if self._scope is None:
            try:
                groq_version = version("groq")
            except Exception:
                logger.debug("Failed to get groq version", exc_info=True)
                groq_version = "unknown"
            self._scope = LaminarInstrumentationScopeAttributes(
                name="groq",
                version=groq_version,
            )
        return self._scope
