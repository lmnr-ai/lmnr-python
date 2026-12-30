"""OpenTelemetry Anthropic instrumentation"""

from __future__ import annotations

from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Sequence,
)
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, cast

from opentelemetry import context as context_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
)
from opentelemetry.trace import Span
from opentelemetry.trace.status import Status, StatusCode
from typing_extensions import TypeVar, override

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.rollout import (
    get_anthropic_rollout_wrapper,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.span_utils import (
    aset_input_attributes,
    aset_response_attributes,
    set_response_attributes,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.streaming import (
    WrappedAsyncMessageStreamManager,
    WrappedMessageStreamManager,
    abuild_from_streaming_response,
    build_from_streaming_response,
    record_span_error,
    wrap_async_stream,
    wrap_stream,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.utils import (
    run_async,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.base_instrumentor import (
    BaseLaminarInstrumentor,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.raw_response import (
    aparse_raw_response,
    as_raw_response,
    parse_raw_stream,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.types import (
    LaminarInstrumentationScopeAttributes,
    LaminarInstrumentorConfig,
    WrappedFunctionSpec,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import (
    dont_throw,
    safe_start_span,
    set_span_attribute,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.wrapper_helpers import (
    stamp_instrumentation_scope,
)
from lmnr.opentelemetry_lib.tracing.anthropic_native import use_native_spans
from lmnr.sdk.log import get_default_logger

# `anthropic` may be missing or older than the names below; keep these imports
# annotation-only (safe under `from __future__ import annotations`). Runtime
# checks import lazily inside the functions that need them.
if TYPE_CHECKING:
    from anthropic.lib.streaming import (
        AsyncMessageStream,
        AsyncMessageStreamManager,
        MessageStream,
        MessageStreamManager,
        ParsedMessageStreamEvent,
    )

logger = get_default_logger(__name__)
T = TypeVar("T")
_instruments = ("anthropic >= 0.3.11",)


def is_streaming_response(response: Any) -> bool:
    obj: object = response
    try:
        from anthropic._streaming import AsyncStream, Stream

        if isinstance(obj, (Stream, AsyncStream)):
            return True
    except ImportError:
        pass

    # For cached streams, they are generators, not Message objects.
    # We check for __next__ and __iter__ for sync generators,
    # and __anext__ and __aiter__ for async generators.
    # This prevents identifying Pydantic models (like Message) as streams.
    return (hasattr(response, "__next__") and hasattr(response, "__iter__")) or (
        hasattr(response, "__anext__") and hasattr(response, "__aiter__")
    )


def is_stream_manager(response: Any) -> bool:
    """Check if response is a MessageStreamManager or AsyncMessageStreamManager"""
    try:
        from anthropic.lib.streaming._messages import (
            AsyncMessageStreamManager,
            MessageStreamManager,
        )

        return isinstance(response, (MessageStreamManager, AsyncMessageStreamManager))
    except ImportError:
        # Check by class name as fallback
        return (
            response.__class__.__name__ == "MessageStreamManager"
            or response.__class__.__name__ == "AsyncMessageStreamManager"
        )


@dont_throw
async def _aset_token_usage(
    span: Span,
    anthropic: Any,
    _request: Any,
    response: Any,
):
    # Handle with_raw_response wrapped responses first
    if response and hasattr(response, "parse") and callable(response.parse):
        try:
            response = response.parse()
        except Exception:
            logger.debug("Failed to parse with_raw_response", exc_info=True)
            return

    usage = getattr(response, "usage", None) if response else None

    if usage:
        prompt_tokens = getattr(usage, "input_tokens", 0)
        cache_read_tokens = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_creation_tokens = getattr(usage, "cache_creation_input_tokens", 0) or 0
    else:
        prompt_tokens = 0
        cache_read_tokens = 0
        cache_creation_tokens = 0

    input_tokens = prompt_tokens + cache_read_tokens + cache_creation_tokens

    if usage:
        completion_tokens = getattr(usage, "output_tokens", 0)
    else:
        completion_tokens = 0
        if hasattr(anthropic, "count_tokens"):
            completion_attr = getattr(response, "completion", None)
            content_attr = getattr(response, "content", None)
            if completion_attr:
                completion_tokens = await anthropic.count_tokens(completion_attr)
            elif content_attr:
                completion_tokens = await anthropic.count_tokens(content_attr[0].text)

    total_tokens = input_tokens + completion_tokens

    content_attr = getattr(response, "content", None)
    completion_attr = getattr(response, "completion", None)

    set_span_attribute(span, GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    set_span_attribute(span, GEN_AI_USAGE_OUTPUT_TOKENS, completion_tokens)
    set_span_attribute(span, "llm.usage.total_tokens", total_tokens)

    set_span_attribute(span, "gen_ai.usage.cache_read.input_tokens", cache_read_tokens)
    set_span_attribute(
        span,
        "gen_ai.usage.cache_write.input_tokens",
        cache_creation_tokens,
    )


@dont_throw
def _set_token_usage(
    span: Span,
    anthropic: Any,
    _request: Any,
    response: Any,
):
    # Handle with_raw_response wrapped responses first
    if response and hasattr(response, "parse") and callable(response.parse):
        try:
            response = response.parse()
        except Exception:
            logger.debug("Failed to parse with_raw_response", exc_info=True)
            return

    usage = getattr(response, "usage", None) if response else None

    if usage:
        prompt_tokens = getattr(usage, "input_tokens", 0)
        cache_read_tokens = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_creation_tokens = getattr(usage, "cache_creation_input_tokens", 0) or 0
    else:
        prompt_tokens = 0
        cache_read_tokens = 0
        cache_creation_tokens = 0

    input_tokens = prompt_tokens + cache_read_tokens + cache_creation_tokens

    if usage:
        completion_tokens = getattr(usage, "output_tokens", 0)
    else:
        completion_tokens = 0
        if hasattr(anthropic, "count_tokens"):
            completion_attr = getattr(response, "completion", None)
            content_attr = getattr(response, "content", None)
            if completion_attr:
                completion_tokens = anthropic.count_tokens(completion_attr)
            elif content_attr:
                completion_tokens = anthropic.count_tokens(content_attr[0].text)

    total_tokens = input_tokens + completion_tokens

    content_attr = getattr(response, "content", None)
    completion_attr = getattr(response, "completion", None)

    set_span_attribute(span, GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    set_span_attribute(span, GEN_AI_USAGE_OUTPUT_TOKENS, completion_tokens)
    set_span_attribute(span, "llm.usage.total_tokens", total_tokens)

    set_span_attribute(span, "gen_ai.usage.cache_read.input_tokens", cache_read_tokens)
    set_span_attribute(
        span,
        "gen_ai.usage.cache_write.input_tokens",
        cache_creation_tokens,
    )


@dont_throw
def _handle_input(span: Span, kwargs: dict[str, Any]):
    if not span.is_recording():
        return
    run_async(aset_input_attributes(span, kwargs))


@dont_throw
async def _ahandle_input(span: Span, kwargs: dict[str, Any]):
    if not span.is_recording():
        return
    await aset_input_attributes(span, kwargs)


@dont_throw
def _handle_response(span: Span, response: Any, record_raw_response: bool = False):
    if not span.is_recording():
        return
    set_response_attributes(span, response)

    if record_raw_response:
        try:
            from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.utils import (
                extract_response_data,
            )
            from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import (
                model_as_dict,
            )
            from lmnr.sdk.utils import json_dumps

            response_data = extract_response_data(response)
            response_dict = model_as_dict(response_data)
            set_span_attribute(span, "lmnr.sdk.raw.response", json_dumps(response_dict))
        except Exception:
            logger.debug("Failed to record raw response", exc_info=True)


@dont_throw
async def _ahandle_response(span: Span, response: Any, record_raw_response: bool = False):
    if not span.is_recording():
        return
    await aset_response_attributes(span, response)

    if record_raw_response:
        try:
            from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.utils import (
                aextract_response_data,
            )
            from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import (
                model_as_dict,
            )
            from lmnr.sdk.utils import json_dumps

            response_data = await aextract_response_data(response)
            response_dict = model_as_dict(response_data)
            set_span_attribute(span, "lmnr.sdk.raw.response", json_dumps(response_dict))
        except Exception:
            logger.debug("Failed to record raw response async", exc_info=True)


def _wrap(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., T],
    instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> (
    T
    | Generator[ParsedMessageStreamEvent]
    | WrappedAsyncMessageStreamManager
    | WrappedMessageStreamManager
    | None
):
    """Instruments and calls every function defined in WRAPPED_FUNCTIONS."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return wrapped(*args, **kwargs)

    span = safe_start_span(
        name=to_wrap.get("span_name") or "anthropic.chat",
        attributes={"gen_ai.system": "anthropic"},
        span_type="LLM",
    )

    if not span:
        logger.warning("Failed to start span for anthropic chat")
        return wrapped(*args, **kwargs)

    stamp_instrumentation_scope(span, to_wrap)
    _handle_input(span, kwargs)

    rollout_wrapper = get_anthropic_rollout_wrapper()
    is_rollout = rollout_wrapper is not None

    try:
        if rollout_wrapper:
            response = rollout_wrapper.wrap_create(
                wrapped,
                instance,
                args,
                kwargs,
                span=span,
                is_streaming=kwargs.get("stream", False),
                is_async=False,
            )
        else:
            response = wrapped(*args, **kwargs)
    except Exception as e:
        record_span_error(span, e)
        raise

    response, raw = parse_raw_stream(kwargs, response)

    if kwargs.get("stream") or is_streaming_response(response):
        stream = build_from_streaming_response(
            span,
            cast("MessageStream", response),
            instance._client,
            kwargs,
            record_raw_response=is_rollout,
        )
        return as_raw_response(kwargs, wrap_stream(response, span, stream), raw)
    elif is_stream_manager(response):
        if response.__class__.__name__ == "AsyncMessageStreamManager":
            return WrappedAsyncMessageStreamManager(
                cast("AsyncMessageStreamManager", response),
                span,
                instance._client,
                kwargs,
                record_raw_response=is_rollout,
            )
        else:
            return WrappedMessageStreamManager(
                cast("MessageStreamManager", response),
                span,
                instance._client,
                kwargs,
                record_raw_response=is_rollout,
            )
    elif response:
        try:
            _handle_response(span, response, record_raw_response=is_rollout)
            if span.is_recording():
                _set_token_usage(
                    span,
                    instance._client,
                    kwargs,
                    response,
                )
        except Exception:
            logger.warning("Failed to set response attributes for anthropic span", exc_info=True)

        if span.is_recording():
            span.set_status(Status(StatusCode.OK))
    span.end()
    return as_raw_response(kwargs, response, raw)


async def _awrap(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., Awaitable[T]],
    instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> (
    T
    | AsyncGenerator[ParsedMessageStreamEvent]
    | WrappedAsyncMessageStreamManager
    | WrappedMessageStreamManager
    | None
):
    """Instruments and calls every function defined in WRAPPED_FUNCTIONS."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return await wrapped(*args, **kwargs)

    span = safe_start_span(
        name=to_wrap.get("span_name") or "anthropic.chat",
        attributes={"gen_ai.system": "anthropic"},
        span_type="LLM",
    )

    if not span:
        logger.warning("Failed to start span for async anthropic chat")
        return await wrapped(*args, **kwargs)

    stamp_instrumentation_scope(span, to_wrap)
    await _ahandle_input(span, kwargs)

    rollout_wrapper = get_anthropic_rollout_wrapper()
    is_rollout = rollout_wrapper is not None

    try:
        if rollout_wrapper:
            response = await rollout_wrapper.wrap_create(
                wrapped,
                instance,
                args,
                kwargs,
                span=span,
                is_streaming=kwargs.get("stream", False),
                is_async=True,
            )
        else:
            response = await wrapped(*args, **kwargs)
    except Exception as e:
        record_span_error(span, e)
        raise

    response, raw = await aparse_raw_response(kwargs, response)

    if kwargs.get("stream") or is_streaming_response(response):
        stream = abuild_from_streaming_response(
            span,
            cast("AsyncMessageStream", response),
            instance._client,
            kwargs,
            record_raw_response=is_rollout,
        )
        return as_raw_response(
            kwargs, wrap_async_stream(response, span, stream), raw, is_async=True
        )
    elif is_stream_manager(response):
        if response.__class__.__name__ == "AsyncMessageStreamManager":
            return WrappedAsyncMessageStreamManager(
                cast("AsyncMessageStreamManager", response),
                span,
                instance._client,
                kwargs,
                record_raw_response=is_rollout,
            )
        else:
            return WrappedMessageStreamManager(
                cast("MessageStreamManager", response),
                span,
                instance._client,
                kwargs,
                record_raw_response=is_rollout,
            )
    elif response:
        await _ahandle_response(span, response, record_raw_response=is_rollout)

        if span.is_recording():
            await _aset_token_usage(
                span,
                instance._client,
                kwargs,
                response,
            )
            span.set_status(Status(StatusCode.OK))
    span.end()
    return as_raw_response(kwargs, response, raw, is_async=True)


WRAPPED_FUNCTIONS: list[WrappedFunctionSpec] = [
    WrappedFunctionSpec(
        package_name="anthropic.resources.completions",
        object_name="Completions",
        method_name="create",
        span_name="anthropic.completion",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.messages",
        object_name="Messages",
        method_name="create",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.messages",
        object_name="Messages",
        method_name="parse",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.messages",
        object_name="Messages",
        method_name="stream",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    # This method is on an async resource, but is meant to be called as
    # an async context manager (async with), which we don't need to await;
    # thus, we wrap it with a sync wrapper
    WrappedFunctionSpec(
        package_name="anthropic.resources.messages",
        object_name="AsyncMessages",
        method_name="stream",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    # Beta API methods (regular Anthropic SDK)
    WrappedFunctionSpec(
        package_name="anthropic.resources.beta.messages.messages",
        object_name="Messages",
        method_name="create",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.beta.messages.messages",
        object_name="Messages",
        method_name="parse",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.beta.messages.messages",
        object_name="Messages",
        method_name="stream",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    # read note on async with above
    WrappedFunctionSpec(
        package_name="anthropic.resources.beta.messages.messages",
        object_name="AsyncMessages",
        method_name="stream",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    # Beta API methods (Bedrock SDK)
    WrappedFunctionSpec(
        package_name="anthropic.lib.bedrock._beta_messages",
        object_name="Messages",
        method_name="create",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.lib.bedrock._beta_messages",
        object_name="Messages",
        method_name="stream",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    # read note on async with above
    WrappedFunctionSpec(
        package_name="anthropic.lib.bedrock._beta_messages",
        object_name="AsyncMessages",
        method_name="stream",
        span_name="anthropic.chat",
        is_async=False,
        wrapper_function=_wrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.completions",
        object_name="AsyncCompletions",
        method_name="create",
        span_name="anthropic.completion",
        is_async=True,
        wrapper_function=_awrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.messages",
        object_name="AsyncMessages",
        method_name="create",
        span_name="anthropic.chat",
        is_async=True,
        wrapper_function=_awrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.messages",
        object_name="AsyncMessages",
        method_name="parse",
        span_name="anthropic.chat",
        is_async=True,
        wrapper_function=_awrap,
    ),
    # Beta API async methods (regular Anthropic SDK)
    WrappedFunctionSpec(
        package_name="anthropic.resources.beta.messages.messages",
        object_name="AsyncMessages",
        method_name="create",
        span_name="anthropic.chat",
        is_async=True,
        wrapper_function=_awrap,
    ),
    WrappedFunctionSpec(
        package_name="anthropic.resources.beta.messages.messages",
        object_name="AsyncMessages",
        method_name="parse",
        span_name="anthropic.chat",
        is_async=True,
        wrapper_function=_awrap,
    ),
    # Beta API async methods (Bedrock SDK)
    WrappedFunctionSpec(
        package_name="anthropic.lib.bedrock._beta_messages",
        object_name="AsyncMessages",
        method_name="create",
        span_name="anthropic.chat",
        is_async=True,
        wrapper_function=_awrap,
    ),
]


class AnthropicInstrumentor(BaseLaminarInstrumentor):
    """An instrumentor for Anthropic's client library."""

    _scope: LaminarInstrumentationScopeAttributes | None = None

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
    def _instrument(self, **kwargs: dict[str, Any]):
        if use_native_spans():
            # The SDK's own spans record the calls; ours would count them twice.
            # See `tracing/anthropic_native.py`.
            logger.debug(
                "ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content: using the anthropic "
                + "SDK's native spans instead of Laminar's anthropic instrumentation"
            )
            return
        super()._instrument(**kwargs)

    @override
    def instrumentation_scope(self) -> LaminarInstrumentationScopeAttributes:
        if self._scope is None:
            try:
                anthropic_version = version("anthropic")
            except Exception:
                logger.debug("Failed to get anthropic version", exc_info=True)
                anthropic_version = "unknown"
            self._scope = LaminarInstrumentationScopeAttributes(
                name="anthropic",
                version=anthropic_version,
            )
        return self._scope
