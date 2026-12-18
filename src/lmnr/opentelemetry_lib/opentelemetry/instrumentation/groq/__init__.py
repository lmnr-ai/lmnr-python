"""OpenTelemetry Groq instrumentation"""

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
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from opentelemetry import context as context_api
from opentelemetry.trace import Span
from opentelemetry.trace.status import Status, StatusCode
from typing_extensions import TypeVar, override
from wrapt import ObjectProxy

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

if TYPE_CHECKING:
    _StreamProxyBase = ObjectProxy[Any]
else:
    # wrapt 1.x proxies are not subscriptable at runtime
    _StreamProxyBase = ObjectProxy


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


class InstrumentedStream(_StreamProxyBase):
    """Proxy over the SDK's `Stream` that iterates through the instrumented chunks.

    Keeps the rest of the `Stream` API (`with`, `close()`, `response`) working.
    """

    def __init__(self, stream: Any, span: Span):
        super().__init__(stream)
        self._self_span: Span = span
        self._self_chunks: Generator[Any] = _create_stream_processor(stream, span)

    @override
    def __iter__(self) -> Self:
        return self

    def __next__(self) -> Any:
        return next(self._self_chunks)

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
        if exc_val is not None and self._self_span.is_recording():
            _record_error(self._self_span, exc_val)
        self.close()

    def close(self) -> None:
        self._self_chunks.close()
        # A stream closed before its first chunk never started the generator.
        _finish_stream(self._self_span, StreamAccumulator())
        self.__wrapped__.close()


class InstrumentedAsyncStream(_StreamProxyBase):
    """Async counterpart of `InstrumentedStream` for the SDK's `AsyncStream`."""

    def __init__(self, stream: Any, span: Span):
        super().__init__(stream)
        self._self_span: Span = span
        self._self_chunks: AsyncGenerator[Any] = _create_async_stream_processor(stream, span)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> Any:
        return await anext(self._self_chunks)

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
        if exc_val is not None and self._self_span.is_recording():
            _record_error(self._self_span, exc_val)
        await self.close()

    async def close(self) -> None:
        await self._self_chunks.aclose()
        _finish_stream(self._self_span, StreamAccumulator())
        await self.__wrapped__.close()

    async def aclose(self) -> None:
        # The instrumented result used to be a bare async generator.
        await self.close()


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
) -> T | InstrumentedStream:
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
            return InstrumentedStream(response, span)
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
) -> T | InstrumentedAsyncStream:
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
    except Exception as e:
        _record_error(span, e)
        raise

    if is_streaming_response(response):
        try:
            return InstrumentedAsyncStream(response, span)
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
