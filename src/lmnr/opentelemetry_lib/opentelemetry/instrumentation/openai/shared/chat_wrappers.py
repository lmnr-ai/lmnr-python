from __future__ import annotations

import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Never, NotRequired, Self, cast

from opentelemetry import context as context_api
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import Span
from opentelemetry.trace.status import Status, StatusCode
from typing_extensions import TypedDict, TypeVar, override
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
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.context_keys import (
    DISABLE_OPENAI_RESPONSES_INSTRUMENTATION_CONTEXT_KEY,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.raw_response import (
    aparse_raw_response,
    as_raw_response,
    parse_raw_stream,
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
    get_current_context,
    get_event_attributes_from_context,
    is_in_litellm_context,
)
from lmnr.sdk.log import get_default_logger
from lmnr.sdk.utils import json_dumps

SPAN_NAME = "openai.chat"

logger = get_default_logger(__name__)
T = TypeVar("T")


class ChatStreamResponse(TypedDict):
    choices: list[dict[str, Any]]
    model: str
    id: str
    service_tier: str | None
    created: NotRequired[int]
    object: NotRequired[str]
    system_fingerprint: NotRequired[str | None]
    moderation: NotRequired[Any]
    usage: NotRequired[Any]
    prompt_filter_results: NotRequired[Any]


def chat_wrapper(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., T],
    instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> T | Generator[Any] | ChatStream | None:
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return wrapped(*args, **kwargs)
    # span needs to be opened and closed manually because the response is a generator

    # LiteLLM calls OpenAI through OpenAI SDK, and to avoid double-instrumentation,
    # we check if we're in a LiteLLM context and return the result directly if so.

    if is_in_litellm_context():
        return wrapped(*args, **kwargs)

    # Set by LaminarAgentsTraceProcessor while an Agents SDK span is active: the
    # SDK's own generation span already records this call. Despite its name the
    # key suppresses both the Responses and the ChatCompletions paths (name kept
    # for lmnr-ts parity).
    if context_api.get_value(
        DISABLE_OPENAI_RESPONSES_INSTRUMENTATION_CONTEXT_KEY, get_current_context()
    ):
        return wrapped(*args, **kwargs)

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
        from lmnr.sdk.debug.replay import replay_enabled

        is_rollout = replay_enabled()
    except Exception:
        is_rollout = False

    try:
        if is_rollout:
            from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai.rollout import (
                get_openai_rollout_wrapper,
            )

            rollout_wrapper = get_openai_rollout_wrapper()
            if rollout_wrapper:
                response = rollout_wrapper.wrap_chat_completion(
                    cast(
                        Callable[..., Any], wrapped
                    ),  # rollout wrapper is typed stricter than this file
                    instance,
                    args,
                    kwargs,
                    span=span,
                    is_streaming=kwargs.get("stream", False),
                    is_async=False,
                )
            else:
                response = wrapped(*args, **kwargs)
        else:
            response = wrapped(*args, **kwargs)
    except Exception as e:
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        attributes = get_event_attributes_from_context()
        span.record_exception(e, attributes=attributes)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()

        raise

    response, raw = parse_raw_stream(kwargs, response)

    if is_streaming_response(response):
        if is_openai_v1():
            stream = ChatStream(
                span,
                response,
                record_raw_response=is_rollout,
            )
            return as_raw_response(kwargs, stream, raw)
        else:
            return _build_from_streaming_response(
                span,
                response,
            )

    _returned_response = _handle_response(
        response,
        span,
        record_raw_response=is_rollout,
    )

    span.end()

    return cast(T, as_raw_response(kwargs, response, raw))


async def achat_wrapper(
    to_wrap: WrappedFunctionSpec,
    wrapped: Callable[..., Awaitable[T]],
    instance: Any,
    args: Sequence[Any],
    kwargs: dict[str, Any],
) -> T | AsyncGenerator[Any, Never] | ChatStream | None:
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return await wrapped(*args, **kwargs)

    if is_in_litellm_context():
        return await wrapped(*args, **kwargs)

    if context_api.get_value(
        DISABLE_OPENAI_RESPONSES_INSTRUMENTATION_CONTEXT_KEY, get_current_context()
    ):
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
        from lmnr.sdk.debug.replay import replay_enabled

        is_rollout = replay_enabled()
    except Exception:
        is_rollout = False

    try:
        if is_rollout:
            import inspect

            from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai.rollout import (
                get_openai_rollout_wrapper,
            )

            rollout_wrapper = get_openai_rollout_wrapper()
            if rollout_wrapper:
                result = rollout_wrapper.wrap_chat_completion(
                    cast(
                        Callable[..., Any], wrapped
                    ),  # rollout wrapper is typed stricter than this file
                    instance,
                    args,
                    kwargs,
                    span=span,
                    is_streaming=kwargs.get("stream", False),
                    is_async=True,
                )
                if inspect.iscoroutine(result):
                    response = await result
                elif inspect.isasyncgen(result):
                    response = result
                else:
                    response = result
            else:
                response = await wrapped(*args, **kwargs)
        else:
            response = await wrapped(*args, **kwargs)
    except Exception as e:
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        attributes = get_event_attributes_from_context()
        span.record_exception(e, attributes=attributes)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()

        raise

    response, raw = await aparse_raw_response(kwargs, response)

    if is_streaming_response(response):
        if is_openai_v1():
            stream = ChatStream(
                span,
                response,
                record_raw_response=is_rollout,
            )
            return as_raw_response(kwargs, stream, raw, is_async=True)
        else:
            return _abuild_from_streaming_response(
                span,
                response,
            )

    _response = _handle_response(
        response,
        span,
        record_raw_response=is_rollout,
    )

    span.end()

    return cast(T, as_raw_response(kwargs, response, raw, is_async=True))


@dont_throw
def _handle_request(
    span: Span,
    kwargs: dict[str, Any],
    instance: Any,
):
    set_request_attributes(span, kwargs, instance)
    set_client_attributes(span, instance)
    if should_send_prompts():
        _set_prompts(span, kwargs.get("messages"))
        if kwargs.get("functions"):
            set_tools_attributes(span, kwargs.get("functions"))
        elif kwargs.get("tools"):
            set_tools_attributes(span, kwargs.get("tools"))
    propagate_trace_context(span, kwargs)


@dont_throw
def _handle_response(
    response: Any,
    span: Span,
    record_raw_response: bool = False,
):
    if is_openai_v1():
        response_dict = model_as_dict(response)
    else:
        response_dict = response

    set_response_attributes(span, response_dict)

    if should_send_prompts():
        _set_completions(span, response_dict.get("choices"))

    if record_raw_response:
        try:
            if hasattr(response, "model_dump_json"):
                set_span_attribute(span, "lmnr.sdk.raw.response", response.model_dump_json())
            else:
                set_span_attribute(span, "lmnr.sdk.raw.response", json_dumps(response_dict))
        except Exception:
            logger.debug("Failed to record raw response", exc_info=True)

    return response


@dont_throw
def _set_prompts(span: Span, messages: list[Any] | None):
    if not span.is_recording() or messages is None:
        return

    processed_messages = []
    for msg in messages:
        msg = msg if isinstance(msg, dict) else model_as_dict(msg)  # pyright: ignore[reportUnknownVariableType]
        processed_msg = dict(msg)  # pyright: ignore[reportUnknownArgumentType]

        if processed_msg.get("tool_calls"):
            processed_msg["tool_calls"] = [model_as_dict(tc) for tc in processed_msg["tool_calls"]]

        processed_messages.append(processed_msg)  # pyright: ignore[reportUnknownMemberType]

    set_span_attribute(span, "gen_ai.input.messages", json_dumps(processed_messages))  # pyright: ignore[reportUnknownArgumentType]


def _set_completions(span: Span, choices: list[dict[str, Any]] | None):
    if choices is None:
        return

    set_span_attribute(span, "gen_ai.output.messages", json_dumps(choices))


if TYPE_CHECKING:
    _ChatStreamBase = ObjectProxy[Any]
else:
    # wrapt 1.x proxies are not subscriptable at runtime
    _ChatStreamBase = ObjectProxy


class ChatStream(_ChatStreamBase):
    _record_raw_response: bool = False
    _complete_response: ChatStreamResponse
    _cleanup_completed: bool = False
    _errored: bool = False

    @override
    def __init__(
        self,
        span: Span,
        response: Any,
        record_raw_response: bool = False,
    ):
        super().__init__(response)

        self._span: Span = span
        self._record_raw_response = record_raw_response
        self._complete_response = {
            "choices": [],
            "model": "",
            "id": "",
            "service_tier": None,
            "moderation": None,
            "created": 0,
            "system_fingerprint": None,
        }

        self._cleanup_completed = False
        self._cleanup_lock: threading.Lock = threading.Lock()

    def __del__(self):
        """Cleanup when object is garbage collected"""
        if hasattr(self, "_cleanup_completed") and not self._cleanup_completed:
            self._ensure_cleanup()

    @override
    def __enter__(self) -> Self:  # pyright: ignore[reportMissingSuperCall]
        return self

    @override
    def __exit__(  # pyright: ignore[reportMissingSuperCall]
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        cleanup_exception = None
        try:
            self._ensure_cleanup()
        except Exception as e:
            cleanup_exception = e
            # Don't re-raise to avoid masking original exception

        result: bool | None
        if hasattr(self.__wrapped__, "__exit__"):
            result = self.__wrapped__.__exit__(exc_type, exc_val, exc_tb)
        else:
            result = None

        if cleanup_exception:
            # Log cleanup exception but don't affect context manager behavior
            logger.debug("Error during ChatStream cleanup in __exit__: %s", cleanup_exception)

        return result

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
        if hasattr(self.__wrapped__, "__aexit__"):
            await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb)

    @override
    def __iter__(self) -> Self:
        return self

    def __aiter__(self) -> Self:
        return self

    def __next__(self) -> Any:
        try:
            chunk = self.__wrapped__.__next__()
        except Exception as e:
            if isinstance(e, StopIteration):
                self._process_complete_response()
            else:
                # Record the error before cleanup: cleanup ends the span, and
                # an ended span ignores further status changes.
                self._record_stream_error(e)
                self._ensure_cleanup()
            raise
        else:
            self._process_item(chunk)
            return chunk

    async def __anext__(self):
        try:
            chunk = await self.__wrapped__.__anext__()
        except Exception as e:
            if isinstance(e, StopAsyncIteration):
                self._process_complete_response()
            else:
                # Record the error before cleanup: cleanup ends the span, and
                # an ended span ignores further status changes.
                self._record_stream_error(e)
                self._ensure_cleanup()
            raise
        else:
            self._process_item(chunk)
            return chunk

    @dont_throw
    def _process_item(self, item: Any):
        self._span.add_event(name="llm.content.completion.chunk")
        if item_id := getattr(item, "id", None):
            self._complete_response["id"] = item_id
        if service_tier := getattr(item, "service_tier", None):
            self._complete_response["service_tier"] = service_tier
        if created := getattr(item, "created", None):
            self._complete_response["created"] = created
        if system_fingerprint := getattr(item, "system_fingerprint", None):
            self._complete_response["system_fingerprint"] = system_fingerprint
        if (moderation := getattr(item, "moderation", None)) is not None:
            self._complete_response["moderation"] = moderation

        _accumulate_stream_items(item, self._complete_response)

    @dont_throw
    def _process_complete_response(self):
        set_response_attributes(self._span, cast(Any, self._complete_response))
        if should_send_prompts():
            _set_completions(self._span, self._complete_response["choices"])

        if self._record_raw_response:
            try:
                set_span_attribute(
                    self._span,
                    "lmnr.sdk.raw.response",
                    json_dumps(cast(Any, self._complete_response)),
                )
            except Exception:
                logger.debug("Failed to set raw response attribute", exc_info=True)

        self._span.set_status(Status(StatusCode.OK))
        self._span.end()
        self._cleanup_completed = True

    @dont_throw
    def _record_stream_error(self, error: BaseException):
        with self._cleanup_lock:
            if self._cleanup_completed or not self._span.is_recording():
                return
            self._span.set_attribute(ERROR_TYPE, error.__class__.__name__)
            self._span.record_exception(error, attributes=get_event_attributes_from_context())
            self._span.set_status(Status(StatusCode.ERROR, str(error)))
            self._errored = True

    @dont_throw
    def _ensure_cleanup(self):
        """Thread-safe cleanup method that handles different cleanup scenarios"""
        with self._cleanup_lock:
            if self._cleanup_completed:
                logger.debug("ChatStream cleanup already completed, skipping")
                return

            try:
                logger.debug("Starting ChatStream cleanup")

                # Set span status and close it
                if self._span and self._span.is_recording():
                    if not self._errored:
                        self._span.set_status(Status(StatusCode.OK))
                    self._span.end()
                    logger.debug("ChatStream span closed successfully")

                self._cleanup_completed = True
                logger.debug("ChatStream cleanup completed successfully")

            except Exception:
                # Log cleanup errors but don't propagate to avoid masking original issues
                logger.debug("Error during ChatStream cleanup", exc_info=True)

                # Still try to close the span even if metrics recording failed
                try:
                    if self._span and self._span.is_recording():
                        self._span.set_status(Status(StatusCode.ERROR, "Cleanup failed"))
                        self._span.end()
                    self._cleanup_completed = True
                except Exception:
                    # Final fallback - just mark as completed to prevent infinite loops
                    self._cleanup_completed = True


# Backward compatibility with OpenAI v0


def _record_stream_error(span: Span, error: BaseException):
    """End the span as failed after the stream raised; the caller re-raises."""
    if span.is_recording():
        span.set_attribute(ERROR_TYPE, error.__class__.__name__)
        span.record_exception(error, attributes=get_event_attributes_from_context())
        span.set_status(Status(StatusCode.ERROR, str(error)))
    span.end()


@dont_throw
def _build_from_streaming_response(
    span: Span,
    response: Any,
) -> Generator[Any]:
    complete_response: ChatStreamResponse = {
        "choices": [],
        "model": "",
        "id": "",
        "service_tier": None,
    }

    try:
        for item in response:
            span.add_event(name="llm.content.completion.chunk")

            item_to_yield = item

            _accumulate_stream_items(item, complete_response)

            yield item_to_yield
    except Exception as e:
        _record_stream_error(span, e)
        raise

    set_response_attributes(span, cast(Any, complete_response))
    if should_send_prompts():
        _set_completions(span, complete_response["choices"])

    span.set_status(Status(StatusCode.OK))
    span.end()


@dont_throw
async def _abuild_from_streaming_response(
    span: Span,
    response: Any,
) -> AsyncGenerator[Any]:
    complete_response: ChatStreamResponse = {
        "choices": [],
        "model": "",
        "id": "",
        "service_tier": None,
    }

    try:
        async for item in response:
            span.add_event(name="llm.content.completion.chunk")

            item_to_yield = item

            _accumulate_stream_items(item, complete_response)

            yield item_to_yield
    except Exception as e:
        _record_stream_error(span, e)
        raise

    set_response_attributes(span, cast(Any, complete_response))
    if should_send_prompts():
        _set_completions(span, complete_response["choices"])

    span.set_status(Status(StatusCode.OK))
    span.end()


def _accumulate_stream_items(
    item: Any,
    complete_response: ChatStreamResponse,
):
    if is_openai_v1():
        item = model_as_dict(item)

    if item.get("model"):
        complete_response["model"] = item["model"]
    if item.get("id"):
        complete_response["id"] = item["id"]
    if item.get("service_tier"):
        complete_response["service_tier"] = item["service_tier"]
    if item.get("created"):
        complete_response["created"] = item["created"]
    if "object" not in complete_response:
        complete_response["object"] = "chat.completion"

    # capture usage information from the last stream chunks
    if item.get("usage"):
        complete_response["usage"] = item.get("usage")
    elif item.get("choices") and item["choices"][0].get("usage"):
        # Some LLM providers like moonshot mistakenly place token usage information within choices[0], handle this.
        complete_response["usage"] = item["choices"][0].get("usage")

    # prompt filter results
    if item.get("prompt_filter_results"):
        complete_response["prompt_filter_results"] = item.get("prompt_filter_results")

    for choice in item.get("choices") or []:  # pyright: ignore[reportUnknownVariableType]
        index = choice.get("index")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        if len(complete_response["choices"]) <= index:
            complete_response["choices"].append(
                {"index": index, "message": {"content": "", "role": ""}}
            )
        complete_choice = complete_response["choices"][index]  # pyright: ignore[reportUnknownVariableType]
        if choice.get("finish_reason"):  # pyright: ignore[reportUnknownMemberType]
            complete_choice["finish_reason"] = choice.get("finish_reason")  # pyright: ignore[reportUnknownMemberType]
        if choice.get("content_filter_results"):  # pyright: ignore[reportUnknownMemberType]
            complete_choice["content_filter_results"] = choice.get(  # pyright: ignore[reportUnknownMemberType]
                "content_filter_results"
            )

        delta = choice.get("delta")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]

        if delta and delta.get("content"):  # pyright: ignore[reportUnknownMemberType]
            complete_choice["message"]["content"] += delta.get("content")  # pyright: ignore[reportUnknownMemberType]

        if delta:
            reasoning = next(
                (
                    val
                    for key in ("reasoning_content", "reasoning", "thinking")
                    if isinstance((val := delta.get(key)), str) and val  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                ),
                None,
            )
            if reasoning:
                complete_choice["message"]["reasoning_content"] = (
                    complete_choice["message"].get("reasoning_content", "") + reasoning  # pyright: ignore[reportUnknownMemberType]
                )

        if delta and delta.get("role"):  # pyright: ignore[reportUnknownMemberType]
            complete_choice["message"]["role"] = delta.get("role")  # pyright: ignore[reportUnknownMemberType]
        if delta and delta.get("tool_calls"):  # pyright: ignore[reportUnknownMemberType]
            tool_calls = delta.get("tool_calls")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if not isinstance(tool_calls, list) or len(tool_calls) == 0:  # pyright: ignore[reportUnknownArgumentType]
                continue

            if not complete_choice["message"].get("tool_calls"):  # pyright: ignore[reportUnknownMemberType]
                complete_choice["message"]["tool_calls"] = []

            for tool_call in tool_calls:  # pyright: ignore[reportUnknownVariableType]
                tool_call_index = tool_call.get("index")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                if tool_call_index is not None:
                    i = int(tool_call_index)  # pyright: ignore[reportUnknownArgumentType]
                else:
                    # Some OpenAI-compatible APIs (e.g. Gemini) omit `index`: a delta that
                    # carries an id or a function name starts a new call, any other delta
                    # continues the last one.
                    function = tool_call.get("function")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                    name = function.get("name") if function else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                    starts_call = bool(tool_call.get("id") or name)  # pyright: ignore[reportUnknownMemberType]
                    existing = len(complete_choice["message"]["tool_calls"])  # pyright: ignore[reportUnknownArgumentType]
                    i = existing if starts_call or existing == 0 else existing - 1
                if len(complete_choice["message"]["tool_calls"]) <= i:  # pyright: ignore[reportUnknownArgumentType]
                    complete_choice["message"]["tool_calls"].append(  # pyright: ignore[reportUnknownMemberType]
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    )

                span_tool_call = complete_choice["message"]["tool_calls"][i]  # pyright: ignore[reportUnknownVariableType]
                span_function = span_tool_call["function"]  # pyright: ignore[reportUnknownVariableType]
                tool_call_function = tool_call.get("function")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

                if tool_call.get("id"):  # pyright: ignore[reportUnknownMemberType]
                    span_tool_call["id"] = tool_call.get("id")  # pyright: ignore[reportUnknownMemberType]
                if tool_call_function and tool_call_function.get("name"):  # pyright: ignore[reportUnknownMemberType]
                    span_function["name"] = tool_call_function.get("name")  # pyright: ignore[reportUnknownMemberType]
                if tool_call_function and tool_call_function.get("arguments"):  # pyright: ignore[reportUnknownMemberType]
                    span_function["arguments"] += tool_call_function.get("arguments")  # pyright: ignore[reportUnknownMemberType]
