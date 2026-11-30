"""Pure functions that convert Langfuse / OpenInference span shapes into
Laminar / OTel GenAI shapes.

No `SpanProcessor` state lives here; `processor.py` calls into these.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, TypeAlias, cast

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.util.types import AttributeValue

from lmnr.opentelemetry_lib.bridges.langfuse.attributes import (
    LANGFUSE_TRACER_NAME,
    OI_LLM_INPUT_MESSAGES,
    OI_LLM_OUTPUT_MESSAGES,
    OI_SPAN_KIND,
)

# A JSON-like value reassembled from openinference's flat, dotted/indexed span
# attributes (see `oi_collect_indexed` / `_oi_assign_path`), or produced by
# reshaping one of those into a GenAI message/tool dict (`oi_message_to_genai`
# / `oi_tool_to_genai`). Deliberately narrower than `AttributeValue`: OTel
# attributes CAN be homogeneous sequences (`Sequence[str]`, ...), but
# openinference never emits one as a leaf here — a real list is always
# expressed as its own family of indexed dotted keys, reassembled into
# `list["OIValue"]` by `_oi_assign_path`. Keeping those sequence variants out
# of the union is what lets `isinstance(cur, list)` narrow to a single
# concrete list type below instead of a union of `list[str] | list[bool] |
# ...`. Containers are plain `dict`/`list` nested to arbitrary depth; `None`
# covers fields looked up with `dict.get` on a reshaped dict.
OIValue: TypeAlias = str | bool | int | float | None | dict[str, "OIValue"] | list["OIValue"]


def parse_json(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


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


def oi_collect_indexed(attrs: dict[str, AttributeValue], prefix: str) -> list[dict[str, OIValue]]:
    """Reassemble openinference's flat indexed attributes into a list of dicts.

    OpenInference flattens nested structures into dotted keys with numeric
    indices, e.g. for `llm.input_messages`:

        llm.input_messages.0.message.role     = "user"
        llm.input_messages.0.message.content  = "hi"
        llm.input_messages.1.message.role     = "assistant"
        llm.input_messages.1.message.tool_calls.0.tool_call.function.name = ...

    Given the list prefix (`llm.input_messages`) this walks every matching key,
    parses the remaining dotted path (treating all-digit segments as list
    indices and everything else as dict keys), and rebuilds the nested
    structure. Returns the list ordered by leading index. Leaf JSON-string
    values (openinference stamps e.g. `*.arguments` as a JSON string) are left
    as-is; the caller decides whether to re-parse.
    """
    by_index: dict[int, dict[str, OIValue]] = {}
    plen = len(prefix) + 1
    for key, value in attrs.items():
        if not isinstance(key, str) or not key.startswith(prefix + "."):  # pyright: ignore[reportUnnecessaryIsInstance]
            continue
        rest = key[plen:]
        segments = rest.split(".")
        if not segments or not segments[0].isdigit():
            continue
        idx = int(segments[0])
        container = by_index.setdefault(idx, {})
        # openinference never emits a real sequence-valued attribute as one of
        # these leaves (see `OIValue`); a genuine list is its own family of
        # indexed dotted keys, reassembled above instead.
        _oi_assign_path(container, segments[1:], cast(OIValue, value))
    return [by_index[i] for i in sorted(by_index)]


def _oi_assign_path(container: dict[str, OIValue], segments: list[str], value: OIValue) -> None:
    """Assign `value` into `container` following a dotted openinference path.

    Numeric segments index into lists, named segments index into dicts. Lists
    are grown with placeholder dicts as needed. The first segment is always a
    dict key (openinference never starts a sub-path with an index once the
    leading list index has been stripped).
    """
    # `cast`, not a plain annotated assignment: pyright flow-narrows a
    # `cur: OIValue = container` assignment to `container`'s own concrete type
    # (`dict[str, OIValue]`) rather than the full `OIValue` union, since that's
    # the most specific type consistent with the declared annotation. The
    # `isinstance(cur, list)` checks below would then be narrowing a `dict`
    # against an unrelated `list`, which pyright resolves by synthesizing a
    # bogus `<subclass of dict and list>` instead of `list[OIValue]`. The cast
    # forces the flow type to the full union so isinstance narrows normally.
    cur: OIValue = cast(OIValue, container)
    for i, seg in enumerate(segments):
        last = i == len(segments) - 1
        nxt = segments[i + 1] if not last else None
        if seg.isdigit():
            seg_idx = int(seg)
            if not isinstance(cur, list):
                return
            while len(cur) <= seg_idx:
                cur.append({})
            if last:
                cur[seg_idx] = value
            else:
                if not isinstance(cur[seg_idx], (dict, list)):
                    cur[seg_idx] = [] if (nxt and nxt.isdigit()) else {}
                cur = cur[seg_idx]
        else:
            if not isinstance(cur, dict):
                return
            if last:
                cur[seg] = value
            else:
                child = cur.get(seg)
                if not isinstance(child, (dict, list)):
                    child = cast(OIValue, [] if (nxt and nxt.isdigit()) else {})
                    cur[seg] = child
                cur = child


def oi_message_to_genai(raw: dict[str, OIValue]) -> dict[str, OIValue]:
    """Convert one reassembled openinference message dict into an OpenAI-style
    GenAI message dict.

    OpenInference nests the message under a `message` key with fields like
    `role`, `content`, `contents` (multi-part), `tool_calls` (each
    `{tool_call: {id, function: {name, arguments}}}`), `tool_call_id`,
    `function_call_name` / `function_call_arguments_json`. We flatten that into
    the `{role, content, tool_calls: [{id, type, function: {...}}]}` shape
    Laminar's other instrumentors emit.
    """
    msg = raw.get("message", raw) if isinstance(raw, dict) else {}  # pyright: ignore[reportUnnecessaryIsInstance]
    if not isinstance(msg, dict):
        return {"role": "assistant", "content": str(msg)}
    out: dict[str, OIValue] = {"role": msg.get("role") or "assistant"}

    content = msg.get("content")
    contents = msg.get("contents")
    if content is not None:
        out["content"] = content
    elif isinstance(contents, list):
        out["content"] = contents

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        converted: list[OIValue] = []
        for tc in tool_calls:
            inner = tc.get("tool_call", tc) if isinstance(tc, dict) else {}  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(inner, dict):
                continue
            fn = inner.get("function", {})
            fn = fn if isinstance(fn, dict) else {}
            converted.append(
                {
                    "id": inner.get("id"),
                    "type": "tool_call",
                    "name": fn.get("name"),
                    "arguments": fn.get("arguments"),
                }
            )
        if converted:
            existing = out.get("content")
            if isinstance(existing, list):
                out["content"] = [*existing, *converted]
            elif isinstance(existing, str):
                out["content"] = [{"type": "text", "text": existing}, *converted]
            else:
                out["content"] = converted

    if msg.get("function_call_name") is not None:
        out["function_call"] = {
            "name": msg.get("function_call_name"),
            "arguments": msg.get("function_call_arguments_json"),
        }
    if msg.get("tool_call_id") is not None:
        out["tool_call_id"] = msg.get("tool_call_id")
    if msg.get("name") is not None:
        out["name"] = msg.get("name")
    return out


def oi_tool_to_genai(raw: dict[str, OIValue]) -> OIValue:
    """Convert one reassembled openinference tool dict into a GenAI tool
    definition.

    OpenInference stamps each tool as `llm.tools.K.tool.json_schema`, where the
    value is the full JSON-schema tool definition (usually a JSON string). We
    return the parsed schema so it lands in `gen_ai.tool.definitions` in the
    same shape OpenAI/litellm tools use.
    """
    tool = raw.get("tool", raw) if isinstance(raw, dict) else raw  # pyright: ignore[reportUnnecessaryIsInstance]
    if isinstance(tool, dict) and "json_schema" in tool:
        return cast(OIValue, parse_json(tool["json_schema"]))
    return tool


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
