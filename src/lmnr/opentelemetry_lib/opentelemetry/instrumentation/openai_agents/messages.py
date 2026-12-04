"""gen_ai message helpers, tool definitions, and LLM attribute helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from lmnr.opentelemetry_lib.tracing.span import LaminarSpan

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.openai_agents.helpers import (
    get_attr_not_none,
    get_first_not_none,
    model_as_dict,
    normalize_messages,
)
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import to_dict
from lmnr.opentelemetry_lib.tracing.attributes import Attributes
from lmnr.sdk.log import get_default_logger
from lmnr.sdk.utils import json_dumps

logger = get_default_logger(__name__)

# ---------------------------------------------------------------------------
# gen_ai.input.messages / gen_ai.output.messages helpers
# ---------------------------------------------------------------------------


def set_lmnr_span_io(
    lmnr_span: LaminarSpan,
    input_data: Any,
    output_data: Any,
) -> None:
    """Set gen_ai.input.messages and gen_ai.output.messages on the span."""
    if input_data is not None:
        lmnr_span.set_attribute("lmnr.span.input", json_dumps(input_data))
    if output_data is not None:
        lmnr_span.set_attribute("lmnr.span.output", json_dumps(output_data))


# Responses-API output blocks (`function_call`, `reasoning`, ...) carry no
# `role`, so a flat array of them is not self-describing and renderers fall
# back to showing a model-authored tool call as the user's. These are the block
# types the model does NOT author; mirrors `responsesItemRole` in the
# frontend's `lib/spans/process-messages.ts`.
_TOOL_OUTPUT_BLOCK_TYPES = frozenset(
    {
        "function_call_output",
        "computer_call_output",
        "local_shell_call_output",
        "mcp_approval_response",
        "custom_tool_call_output",
    }
)


def _with_roles(blocks: list[Any]) -> list[Any]:
    """Stamp authorship onto blocks that carry no role of their own."""
    result: list[Any] = []
    for block in blocks:
        if isinstance(block, dict) and not block.get("role"):  # pyright: ignore[reportUnknownMemberType]
            is_tool_output = block.get("type") in _TOOL_OUTPUT_BLOCK_TYPES  # pyright: ignore[reportUnknownMemberType]
            block = {**block, "role": "tool" if is_tool_output else "assistant"}  # pyright: ignore[reportUnknownVariableType]
        result.append(block)
    return result


def _message_text(message: Any) -> str:
    """Flatten a message's content to text, for str and content-block shapes."""
    if not isinstance(message, dict):
        return ""
    content = message.get("content")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        blocks = [
            cast(dict[str, Any], block)
            for block in cast(list[Any], content)
            if isinstance(block, dict)
        ]
        parts = [str(block.get("text") or block.get("input_text") or "") for block in blocks]
        return "".join(parts).strip()
    return ""


def set_gen_ai_input_messages(
    lmnr_span: LaminarSpan,
    input_data: Any,
    system_instructions: str | None = None,
) -> None:
    """Set gen_ai.input.messages on the span.

    If system_instructions is provided, prepend a system message so the span
    reflects the full prompt actually sent to the model.
    """
    if input_data is None and not system_instructions:
        return
    messages = normalize_messages(input_data) if input_data is not None else []
    # The ChatCompletions path already inserts the system message into
    # span_data.input, the Responses path does not (it sends `instructions` as a
    # separate API field), so prepending unconditionally duplicates it there.
    already_present = any(
        message.get("role") == "system"
        and _message_text(message) == (system_instructions or "").strip()
        for message in messages
    )
    if system_instructions and not already_present:
        messages.insert(
            0,
            {
                "role": "system",
                "content": [{"type": "input_text", "text": system_instructions}],
            },
        )
    if messages:
        lmnr_span.set_attribute("gen_ai.input.messages", json_dumps(messages))


def set_gen_ai_output_messages(lmnr_span: LaminarSpan, output_data: Any) -> None:
    """Set gen_ai.output.messages on the span."""
    if output_data is None:
        return
    messages = _with_roles(normalize_messages(output_data, role="assistant"))
    if messages:
        lmnr_span.set_attribute("gen_ai.output.messages", json_dumps(messages))


def set_gen_ai_output_messages_from_response(
    lmnr_span: LaminarSpan,
    response: Any,
) -> None:
    """Extract and set gen_ai.output.messages from a Response object."""
    if response is None:
        return

    output_items = getattr(response, "output", None)
    if not output_items:
        return

    if not isinstance(output_items, list):
        logger.debug(
            "Laminar OpenAI agents instrumentation, failed to parse output items. Expected array"
        )
        return

    # A flat list of output blocks, like every other gen_ai.output.messages
    # producer; the `{id, object, output}` envelope rendered as one opaque blob.
    messages = _with_roles(
        [model_as_dict(item) or {"content": str(item)} for item in cast(list[Any], output_items)]
    )
    lmnr_span.set_attribute("gen_ai.output.messages", json_dumps(messages))


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


def set_tool_definitions_from_response(
    lmnr_span: LaminarSpan,
    response: Any,
) -> None:
    """Extract gen_ai.tool.definitions from a Response object's tools field."""
    tools = getattr(response, "tools", None)
    if not tools:
        return

    tool_defs = []
    for tool in tools:
        tool_dict = model_as_dict(tool)
        if not tool_dict:
            continue
        tool_type = tool_dict.get("type")
        if tool_type == "function":
            func_def = {}
            func_def["type"] = "function"
            function_info = tool_dict.get("function")
            if function_info is None:
                function_info = tool_dict
            func_def["function"] = {
                "name": function_info.get("name", ""),
            }
            desc = function_info.get("description")
            if desc:
                func_def["function"]["description"] = desc
            params = function_info.get("parameters")
            if params:
                func_def["function"]["parameters"] = params
            strict = function_info.get("strict")
            if strict is not None:
                func_def["function"]["strict"] = strict
            tool_defs.append(func_def)  # pyright: ignore[reportUnknownMemberType]
        else:
            tool_defs.append(tool_dict)  # pyright: ignore[reportUnknownMemberType]

    if tool_defs:
        lmnr_span.set_attribute("gen_ai.tool.definitions", json_dumps(tool_defs))  # pyright: ignore[reportUnknownArgumentType]


# ---------------------------------------------------------------------------
# LLM attributes (model, usage, response_id)
# ---------------------------------------------------------------------------


def provider_from_model(model: Any) -> str:
    """Derive gen_ai.system from a model name.

    `LitellmModel` routes through the Agents SDK with a litellm model string,
    which is `<provider>/<model>` (`anthropic/claude-sonnet-5`,
    `gemini/gemini-3-pro`, `azure/gpt-4o`). Hardcoding "openai" mislabels every
    one of those. A bare name has no prefix to read and is an OpenAI model.
    """
    if isinstance(model, str) and "/" in model:
        provider = model.split("/", 1)[0].strip()
        if provider:
            return provider
    return "openai"


def apply_llm_attributes(
    lmnr_span: LaminarSpan,
    data: dict[str, Any],
) -> None:
    if not data:
        return

    model = data.get("model")
    if model:
        lmnr_span.set_attribute(Attributes.REQUEST_MODEL.value, model)
        lmnr_span.set_attribute(Attributes.RESPONSE_MODEL.value, model)
        lmnr_span.set_attribute(Attributes.PROVIDER.value, provider_from_model(model))

    usage = data.get("usage")
    if usage is not None:
        _apply_usage(lmnr_span, usage)

    response_id = data.get("response_id")
    if response_id is None:
        response_id = data.get("id")
    if response_id is not None:
        lmnr_span.set_attribute(Attributes.RESPONSE_ID.value, response_id)


def _apply_usage(lmnr_span: LaminarSpan, usage: Any) -> None:
    """Extract token usage from a usage object or dict, handling zero correctly."""
    if usage is None:
        return
    cached_input_tokens = 0
    cache_write_tokens = None
    reasoning_output_tokens = 0
    input_tokens_details = None
    output_tokens_details = None

    if isinstance(usage, dict):
        usage = cast(dict[str, int | dict[str, int]], usage)
        input_tokens = cast(
            int | None,
            get_first_not_none(
                usage,
                "input_tokens",
                "prompt_tokens",
                "input",
            ),
        )
        output_tokens = cast(
            int | None,
            get_first_not_none(
                usage,
                "output_tokens",
                "completion_tokens",
                "output",
            ),
        )
        total_tokens = cast(int | None, get_first_not_none(usage, "total_tokens", "total"))
        input_tokens_details = cast(
            dict[str, int] | None,
            get_first_not_none(
                usage,
                "input_tokens_details",
                "prompt_tokens_details",
            ),
        )
        output_tokens_details = cast(
            dict[str, int] | None,
            get_first_not_none(
                usage,
                "output_tokens_details",
                "completion_tokens_details",
            ),
        )
    else:
        # Object with attributes (e.g. ResponseUsage)
        input_tokens = cast(int | None, get_attr_not_none(usage, "input_tokens", "prompt_tokens"))
        output_tokens = cast(
            int | None, get_attr_not_none(usage, "output_tokens", "completion_tokens")
        )
        total_tokens = cast(int | None, get_attr_not_none(usage, "total_tokens"))
        input_tokens_details = cast(
            dict[str, int] | None,
            get_attr_not_none(usage, "input_tokens_details", "prompt_tokens_details"),
        )
        output_tokens_details = cast(
            dict[str, int] | None,
            get_attr_not_none(usage, "output_tokens_details", "completion_tokens_details"),
        )

    if input_tokens_details:
        input_details = to_dict(input_tokens_details)
        cached_input_tokens = cast(int | None, input_details.get("cached_tokens", 0))
        cache_write_tokens = cast(int | None, input_details.get("cache_write_tokens"))
    if output_tokens_details:
        reasoning_output_tokens = cast(
            int | None, to_dict(output_tokens_details).get("reasoning_tokens")
        )
    if input_tokens is not None:
        lmnr_span.set_attribute(Attributes.INPUT_TOKEN_COUNT.value, input_tokens)
    if cached_input_tokens:
        lmnr_span.set_attribute("gen_ai.usage.cache_read.input_tokens", cached_input_tokens)
    if cache_write_tokens is not None:
        lmnr_span.set_attribute("gen_ai.usage.cache_write.input_tokens", cache_write_tokens)
    if output_tokens is not None:
        lmnr_span.set_attribute(Attributes.OUTPUT_TOKEN_COUNT.value, output_tokens)
    if reasoning_output_tokens:
        lmnr_span.set_attribute("gen_ai.usage.reasoning.output_tokens", reasoning_output_tokens)
    if total_tokens is not None:
        lmnr_span.set_attribute(Attributes.TOTAL_TOKEN_COUNT.value, total_tokens)
    elif input_tokens is not None and output_tokens is not None:
        lmnr_span.set_attribute(Attributes.TOTAL_TOKEN_COUNT.value, input_tokens + output_tokens)


def response_to_llm_data(response: Any) -> dict[str, Any]:
    if response is None:
        return {}
    return {
        "model": getattr(response, "model", None),
        "usage": getattr(response, "usage", None),
        "response_id": getattr(response, "id", None),
    }
