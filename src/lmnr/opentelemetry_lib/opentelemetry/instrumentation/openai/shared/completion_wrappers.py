from collections.abc import Awaitable, Callable, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, cast

from opentelemetry import context as context_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import Span
from opentelemetry.trace.status import Status, StatusCode
from typing_extensions import TypedDict, TypeVar
from wrapt import ObjectProxy

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai.shared import (
    is_streaming_response,
    propagate_trace_context,
    set_client_attributes,
    set_request_attributes,
    set_response_attributes,
    set_tools_attributes,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai.utils import (
    is_openai_v1,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.types import (
    WrappedFunctionSpec,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import (
    dont_throw,
    model_as_dict,
    safe_start_span,
    set_span_attribute,
    should_send_prompts,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.wrapper_helpers import (
    stamp_instrumentation_scope,
)
from lmnr.opentelemetry_lib.tracing.context import (
    get_event_attributes_from_context,
)
from lmnr.sdk.log import get_default_logger
from lmnr.sdk.utils import json_dumps

SPAN_NAME = "openai.completion"

logger = get_default_logger(__name__)
T = TypeVar("T")


class CompletionStreamResponse(TypedDict):
    choices: list[dict[str, Any]]
    model: str
    id: str


def completion_wrapper(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., T],
    instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> T | None:
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return wrapped(*args, **kwargs)

    # span needs to be opened and closed manually because the response is a generator
    span = safe_start_span(
        name=to_wrap.get("span_name") or SPAN_NAME,
        attributes={"gen_ai.system": "openai"},
        span_type="LLM",
    )
    if span is None:
        return wrapped(*args, **kwargs)

    stamp_instrumentation_scope(span, to_wrap)
    _handle_request(span, kwargs, instance)

    try:
        response = wrapped(*args, **kwargs)
    except Exception as e:
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        attributes = get_event_attributes_from_context()
        span.record_exception(e, attributes=attributes)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    if is_streaming_response(response):
        # span will be closed after the stream is done
        return cast(T, CompletionStream(span, response))
    else:
        _handle_response(response, span)

    span.end()
    return response


async def acompletion_wrapper(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., Awaitable[T]],
    instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> T | None:
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return await wrapped(*args, **kwargs)

    span = safe_start_span(
        name=to_wrap.get("span_name") or SPAN_NAME,
        attributes={"gen_ai.system": "openai"},
        span_type="LLM",
    )
    if span is None:
        return await wrapped(*args, **kwargs)

    stamp_instrumentation_scope(span, to_wrap)
    _handle_request(span, kwargs, instance)

    try:
        response = await wrapped(*args, **kwargs)
    except Exception as e:
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        attributes = get_event_attributes_from_context()
        span.record_exception(e, attributes=attributes)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    if is_streaming_response(response):
        # span will be closed after the stream is done
        return cast(T, CompletionStream(span, response))
    else:
        _handle_response(response, span)

    span.end()
    return response


@dont_throw
def _handle_request(
    span: Span,
    kwargs: dict[str, Any],
    instance: Any,
):
    set_request_attributes(span, kwargs, instance)
    if should_send_prompts():
        _set_prompts(span, kwargs.get("prompt") or "")
        set_tools_attributes(span, kwargs.get("functions"))
    set_client_attributes(span, instance)
    propagate_trace_context(span, kwargs)


@dont_throw
def _handle_response(
    response: Any,
    span: Span,
):
    if is_openai_v1():
        response_dict = model_as_dict(response)
    else:
        response_dict = response

    set_response_attributes(span, response_dict)
    if should_send_prompts():
        _set_completions(span, response_dict.get("choices") or [])


def _set_prompts(span: Span, prompt: str | list[str]):
    if not span.is_recording() or not prompt:
        return

    if isinstance(prompt, list):
        messages = [{"role": "user", "content": p} for p in prompt]
    else:
        messages = [{"role": "user", "content": prompt}]
    set_span_attribute(span, "gen_ai.input.messages", json_dumps(messages))


@dont_throw
def _set_completions(
    span: Span,
    choices: list[dict[str, Any]],
):
    if not span.is_recording() or not choices:
        return

    set_span_attribute(span, "gen_ai.output.messages", json_dumps(choices))


def _record_stream_error(span: Span, error: BaseException):
    """End the span as failed after the stream raised; the caller re-raises."""
    if span.is_recording():
        span.set_attribute(ERROR_TYPE, error.__class__.__name__)
        span.record_exception(error, attributes=get_event_attributes_from_context())
        span.set_status(Status(StatusCode.ERROR, str(error)))
    span.end()


if TYPE_CHECKING:
    _CompletionStreamBase = ObjectProxy[Any]
else:
    # wrapt 1.x proxies are not subscriptable at runtime
    _CompletionStreamBase = ObjectProxy


class CompletionStream(_CompletionStreamBase):
    """Proxy over a legacy completions `Stream` / `AsyncStream`.

    A proxy rather than a generator, so the caller keeps the Stream API
    (context manager, `close()`, `response`). The span ends exactly once: on
    exhaustion, error, close, context-manager exit or garbage collection.
    """

    # `_self_` attributes are stored on the proxy, not on the wrapped stream
    _self_done: bool = True

    def __init__(self, span: Span, response: Any):
        super().__init__(response)
        self._self_span: Span = span
        self._self_response: CompletionStreamResponse = {
            "choices": [],
            "model": "",
            "id": "",
        }
        self._self_done = False

    def __del__(self):
        self._finish()

    def __iter__(self) -> Self:
        return self

    def __aiter__(self) -> Self:
        return self

    def __next__(self) -> Any:
        try:
            item = self.__wrapped__.__next__()
        except StopIteration:
            self._finish()
            raise
        except BaseException as e:
            self._fail(e)
            raise
        _ = _accumulate_streaming_response(self._self_response, item)
        return item

    async def __anext__(self) -> Any:
        try:
            item = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._finish()
            raise
        except BaseException as e:
            self._fail(e)
            raise
        _ = _accumulate_streaming_response(self._self_response, item)
        return item

    def __enter__(self) -> Self:  # pyright: ignore[reportMissingSuperCall]
        return self

    def __exit__(  # pyright: ignore[reportMissingSuperCall]
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        if exc_val is not None:
            self._fail(exc_val)
        else:
            self._finish()
        if hasattr(self.__wrapped__, "__exit__"):
            return self.__wrapped__.__exit__(exc_type, exc_val, exc_tb)
        if hasattr(self.__wrapped__, "close"):
            self.__wrapped__.close()
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_val is not None:
            self._fail(exc_val)
        else:
            self._finish()
        if hasattr(self.__wrapped__, "__aexit__"):
            await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb)
        elif hasattr(self.__wrapped__, "aclose"):
            await self.__wrapped__.aclose()

    def close(self) -> Any:
        # `AsyncStream.close` is a coroutine function: hand its coroutine back
        self._finish()
        if hasattr(self.__wrapped__, "close"):
            return self.__wrapped__.close()
        if hasattr(self.__wrapped__, "aclose"):
            return self.__wrapped__.aclose()
        return None

    @dont_throw
    def _fail(self, error: BaseException):
        if not self._self_done:
            self._self_done = True
            _record_stream_error(self._self_span, error)

    @dont_throw
    def _finish(self):
        if self._self_done:
            return
        self._self_done = True
        set_response_attributes(self._self_span, cast(Any, self._self_response))
        if should_send_prompts():
            _set_completions(self._self_span, self._self_response["choices"])
        self._self_span.set_status(Status(StatusCode.OK))
        self._self_span.end()


@dont_throw
def _accumulate_streaming_response(
    complete_response: CompletionStreamResponse,
    item: Any,
) -> CompletionStreamResponse:
    if is_openai_v1():
        item = model_as_dict(item)

    complete_response["model"] = item.get("model") or ""
    complete_response["id"] = item.get("id") or ""
    for choice in item.get("choices"):
        index = choice.get("index")
        if len(complete_response["choices"]) <= index:
            complete_response["choices"].append({"index": index, "text": ""})
        complete_choice = complete_response["choices"][index]  # pyright: ignore[reportUnknownVariableType]
        if choice.get("finish_reason"):
            complete_choice["finish_reason"] = choice.get("finish_reason")

        if choice.get("text"):
            complete_choice["text"] += choice.get("text")

    return complete_response
