"""Pure functions that convert Langfuse / OpenInference span shapes into
Laminar / OTel GenAI shapes.

No `SpanProcessor` state lives here; `processor.py` calls into these.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.util.types import AttributeValue

from lmnr.opentelemetry_lib.bridges.langfuse.attributes import LANGFUSE_TRACER_NAME
from lmnr.opentelemetry_lib.bridges.shared.openinference import (
    OI_LLM_INPUT_MESSAGES,
    OI_LLM_OUTPUT_MESSAGES,
    OI_SPAN_KIND,
    parse_json,
)

# Responses API request keys `langfuse.openai` records next to `input`.
_RESPONSES_PROMPT_KEYS = {"input", "instructions", "tools", "tool_choice", "parallel_tool_calls"}


def genai_input_from_langfuse(input_raw: Any) -> tuple[list[Any], Any] | None:
    """Split a Langfuse LLM input into (messages, tool_definitions).

    Shapes `langfuse.openai` records (`_extract_chat_prompt`,
    `_extract_responses_prompt`):

    - chat: a bare message list, or `{messages, tools|functions, ...}` when the
      call passed tools;
    - Responses API: the `input` (string or item list, with `instructions`
      already prepended as a system message), or `{input, tools, tool_choice,
      ...}` when the call passed tools.

    A bare string (legacy completions, manual generations) is a user message.
    Returns None for any other shape; the caller keeps the raw input.
    """
    parsed = parse_json(input_raw)
    if isinstance(parsed, str):
        return ([{"role": "user", "content": parsed}], None) if parsed else None
    if isinstance(parsed, list):
        return cast(list[Any], parsed), None
    if not isinstance(parsed, dict):
        return None
    prompt = cast(dict[str, Any], parsed)
    tools = prompt.get("tools")
    if tools is None:
        tools = prompt.get("functions")
    if isinstance(prompt.get("messages"), list):
        return prompt["messages"], tools
    if "input" in prompt and set(prompt) <= _RESPONSES_PROMPT_KEYS:
        inp = prompt["input"]
        if isinstance(inp, str):
            messages: list[Any] = [{"role": "user", "content": inp}]
        elif isinstance(inp, list):
            messages = list(cast(list[Any], inp))
        else:
            return None
        instructions = prompt.get("instructions")
        if isinstance(instructions, str) and instructions:
            messages.insert(0, {"role": "system", "content": instructions})
        return messages, tools
    return None


def split_messages_and_tool_defs_langchain(
    messages: Any,
) -> tuple[Any, list[Any] | None]:
    """Splits langfuse.langchain input into the actual messages and tool definitions

    The callback inlines tool definitions into the message array as messages with
    role "tool" and a "content" dict. Two provider-specific shapes occur:

    * OpenAI: ``{"type": "function", "function": {...}}`` — the actual definition
      lives under the ``"function"`` key.
    * Anthropic: ``{"name", "input_schema", "description"}`` — the content dict IS
      the definition (already the Anthropic-native shape Laminar's own Anthropic
      instrumentor emits into ``gen_ai.tool.definitions``).

    Both are pulled out into the tool-definitions list; everything else stays a
    message.
    """
    if not isinstance(messages, list):
        return (messages, None)
    new_msgs = []
    tool_defs = []
    for msg in messages:  # pyright: ignore[reportUnknownVariableType]
        if isinstance(msg, dict) and msg.get("role") == "tool":  # pyright: ignore[reportUnknownMemberType]
            content = msg.get("content")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
            if isinstance(content, dict):
                if content.get("type") == "function" and isinstance(  # pyright: ignore[reportUnknownMemberType]
                    content.get("function"),
                    dict,  # pyright: ignore[reportUnknownMemberType]
                ):
                    tool_defs.append(content["function"])  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                    continue
                if "input_schema" in content and "name" in content:
                    tool_defs.append(content)  # pyright: ignore[reportUnknownMemberType]
                    continue
        new_msgs.append(msg)  # pyright: ignore[reportUnknownMemberType]
    return (new_msgs, tool_defs)  # pyright: ignore[reportUnknownVariableType]


def genai_output_from_langfuse(output_raw: Any) -> list[Any] | None:
    """A Langfuse LLM output as a list, before `normalize_messages`.

    `langfuse.openai` records one message dict (chat), a bare string (streamed
    chat text), or the Responses API output items (a list, or the only item
    as a dict). Returns None for any other shape; the caller keeps the raw
    output.
    """
    parsed = parse_json(output_raw)
    if isinstance(parsed, list):
        return cast(list[Any], parsed)
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, str) and parsed:
        return [{"role": "assistant", "content": parsed}]
    return None


def _sum_fields(details: dict[str, Any], keep: Callable[[str], bool]) -> float | None:
    values = [v for k, v in details.items() if keep(k) and isinstance(v, (int, float))]
    return sum(values) if values else None


def _is_input_key(k: str) -> bool:
    return k in ("input", "prompt_tokens", "input_tokens") or (
        k.startswith("input_") and k != "input_tokens"
    )


def _is_output_key(k: str) -> bool:
    return k in ("output", "completion_tokens", "output_tokens") or (
        k.startswith("output_") and k != "output_tokens"
    )


def usage_attributes(
    usage: Any,
    cost: Any,
    tokens: tuple[str, str, str, str, str, str],
    costs: tuple[str, str, str],
) -> dict[str, AttributeValue]:
    """Map Langfuse `usage_details` / `cost_details` to GenAI usage attributes.

    Langfuse's details are additive: `input` excludes cached tokens, which come
    as separate `input_*` keys (`input_cached_tokens`, `input_cache_read`,
    `input_cache_creation`, ...), and the same for `output_*` (reasoning).
    Laminar's `gen_ai.usage.input_tokens` includes cached tokens, so the totals
    are sums. `tokens` is (input, output, total, cache read, cache write,
    reasoning) attribute names; `costs` is (input, output, total).
    """
    out: dict[str, AttributeValue] = {}
    if isinstance(usage, dict):
        details = cast(dict[str, Any], usage)
        input_tokens = _sum_fields(details, _is_input_key)
        output_tokens = _sum_fields(details, _is_output_key)
        total_tokens = _sum_fields(details, lambda k: k in ("total", "total_tokens"))
        cache_read = _sum_fields(
            details, lambda k: k.startswith("input_") and ("cache_read" in k or "cached" in k)
        )
        cache_write = _sum_fields(
            details,
            lambda k: k.startswith("input_") and ("cache_creation" in k or "cache_write" in k),
        )
        reasoning = _sum_fields(details, lambda k: k.startswith("output_") and "reasoning" in k)
        if total_tokens is None and (input_tokens is not None or output_tokens is not None):
            total_tokens = (input_tokens or 0) + (output_tokens or 0)
        for name, value in zip(
            tokens,
            (input_tokens, output_tokens, total_tokens, cache_read, cache_write, reasoning),
            strict=True,
        ):
            if value is not None:
                out[name] = int(value)
    if isinstance(cost, dict):
        details = cast(dict[str, Any], cost)
        input_cost = _sum_fields(details, lambda k: k == "input" or k.startswith("input_"))
        output_cost = _sum_fields(details, lambda k: k == "output" or k.startswith("output_"))
        total_cost = _sum_fields(details, lambda k: k == "total")
        if total_cost is None and (input_cost is not None or output_cost is not None):
            total_cost = (input_cost or 0.0) + (output_cost or 0.0)
        for name, value in zip(costs, (input_cost, output_cost, total_cost), strict=True):
            if value is not None:
                out[name] = float(value)
    return out


def is_openinference_span(span: ReadableSpan) -> bool:
    attrs = span.attributes or {}
    if OI_SPAN_KIND in attrs:
        return True
    return any(
        isinstance(k, str)  # pyright: ignore[reportUnnecessaryIsInstance]
        and (
            k.startswith(
                (OI_LLM_INPUT_MESSAGES + ".", OI_LLM_OUTPUT_MESSAGES + ".", "llm.token_count.")
            )
        )
        for k in attrs
    )


def is_langfuse_span(span: ReadableSpan) -> bool:
    scope = getattr(span, "instrumentation_scope", None)
    if scope is not None and scope.name == LANGFUSE_TRACER_NAME:
        return True
    attrs = span.attributes or {}
    return any(isinstance(k, str) and k.startswith("langfuse.") for k in attrs)  # pyright: ignore[reportUnnecessaryIsInstance]
