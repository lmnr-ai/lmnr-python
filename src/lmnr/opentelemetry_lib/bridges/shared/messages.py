"""LLM input / output messages in Laminar's shape, for every bridge."""

from __future__ import annotations

from typing import Any, cast

_TEXT_PART_TYPES = {"text", "input_text", "output_text"}
# Responses API items that hold an assistant tool call, and their results.
_RESPONSES_CALL_TYPES = {"function_call", "custom_tool_call"}
_RESPONSES_CALL_OUTPUT_TYPES = {"function_call_output", "custom_tool_call_output"}


def _tool_call_part(call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
    return {"type": "tool_call", "id": call_id, "name": name, "arguments": arguments}


def _reasoning_text(item: dict[str, Any]) -> str:
    """Summary (else raw reasoning) text of a Responses API reasoning item."""
    for key in ("summary", "content"):
        blocks = item.get(key)
        if isinstance(blocks, list):
            texts = [
                cast(dict[str, Any], b)["text"]
                for b in cast(list[Any], blocks)
                if isinstance(b, dict) and isinstance(cast(dict[str, Any], b).get("text"), str)
            ]
            if texts:
                return "\n\n".join(texts)
    return ""


def _normalize_part(part: Any) -> list[Any]:
    """One content part in Laminar's shape (`text`, `reasoning`, `tool_call`);
    an empty list drops it. Unknown parts are kept as they are."""
    if isinstance(part, str):
        return [{"type": "text", "text": part}]
    if not isinstance(part, dict):
        return [part]
    p = cast(dict[str, Any], part)
    kind = p.get("type")
    if kind in _TEXT_PART_TYPES and isinstance(p.get("text"), str):
        return [{"type": "text", "text": p["text"]}]
    if kind == "tool_call":
        # LangChain names the arguments `args`.
        args = p["arguments"] if "arguments" in p else p.get("args")
        return [_tool_call_part(p.get("id"), p.get("name"), args)]
    if kind == "tool_use":
        return [_tool_call_part(p.get("id"), p.get("name"), p.get("input"))]
    if kind in _RESPONSES_CALL_TYPES:
        args = p["arguments"] if "arguments" in p else p.get("input")
        return [_tool_call_part(p.get("call_id") or p.get("id"), p.get("name"), args)]
    if kind in ("reasoning", "thinking"):
        text = p.get("text") if kind == "reasoning" else p.get("thinking")
        if not isinstance(text, str):
            text = _reasoning_text(p)
        return [{"type": "reasoning", "text": text}] if text else []
    if kind == "redacted_thinking":
        return []
    # openinference message contents: `{message_content: {type, text}}`, and
    # `{message_content: {type: "tool_use"}, tool_call: {...}}` for Anthropic.
    content = p.get("message_content")
    if kind is None and isinstance(content, dict):
        tc = p.get("tool_call")
        if isinstance(tc, dict):
            tool_call = cast(dict[str, Any], tc)
            fn = tool_call.get("function")
            fn = cast(dict[str, Any], fn) if isinstance(fn, dict) else {}
            return [_tool_call_part(tool_call.get("id"), fn.get("name"), fn.get("arguments"))]
        if cast(dict[str, Any], content).get("type") == "tool_use":
            return []
        return _normalize_part(content)
    return [p]


def _dedupe_tool_calls(parts: list[Any]) -> list[Any]:
    """Drop repeated tool calls (same id) within one message: LangChain keeps a
    call both in the content blocks (Anthropic `tool_use`, Responses
    `function_call`) and in `tool_calls`."""
    seen: set[str] = set()
    out: list[Any] = []
    for part in parts:
        if isinstance(part, dict) and cast(dict[str, Any], part).get("type") == "tool_call":
            call_id = cast(dict[str, Any], part).get("id")
            if isinstance(call_id, str) and call_id:
                if call_id in seen:
                    continue
                seen.add(call_id)
        out.append(part)
    return out


def _collapse(parts: list[Any]) -> Any:
    """Content parts as message content. A single text part becomes a string,
    so `"hi"` and `[{"type": "text", "text": "hi"}]` hash the same."""
    if len(parts) == 1 and isinstance(parts[0], dict):
        only = cast(dict[str, Any], parts[0])
        if only.get("type") == "text" and set(only) == {"type", "text"}:
            return only["text"]
    return parts


def _normalize_content(content: Any) -> Any:
    if isinstance(content, list):
        return _collapse(
            _dedupe_tool_calls([p for c in cast(list[Any], content) for p in _normalize_part(c)])
        )
    return content


def _normalize_message(msg: dict[str, Any], is_output: bool) -> list[dict[str, Any]]:
    """A chat message as `{role, content, tool_call_id?, name?}`; provider
    extras (`refusal`, `annotations`, LangChain's `additional_kwargs`, ...)
    are dropped so a turn's output equals its copy in the next call's history.
    Anthropic `tool_result` parts become `tool` messages."""
    role = msg.get("role")
    if role == "model" or (role is None and is_output):
        role = "assistant"
    content = msg.get("content")
    parts: list[Any] | None = None
    if isinstance(content, list):
        parts = [p for c in cast(list[Any], content) for p in _normalize_part(c)]

    calls: list[Any] = []
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in cast(list[Any], tool_calls):
            fn = cast(dict[str, Any], tc).get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                fn = cast(dict[str, Any], fn)
                calls.append(
                    _tool_call_part(
                        cast(dict[str, Any], tc).get("id"), fn.get("name"), fn.get("arguments")
                    )
                )
            elif isinstance(tc, dict) and "type" not in tc and "name" in tc:
                # LangChain `{id, name, args}`.
                calls.extend(_normalize_part({**cast(dict[str, Any], tc), "type": "tool_call"}))
            else:
                calls.extend(_normalize_part(tc))
    function_call = msg.get("function_call")
    if isinstance(function_call, dict):
        fc = cast(dict[str, Any], function_call)
        calls.append(_tool_call_part(None, fc.get("name"), fc.get("arguments")))
    if calls:
        if parts is None:
            parts = (
                [{"type": "text", "text": content}] if isinstance(content, str) and content else []
            )
        parts.extend(calls)

    results: list[dict[str, Any]] = []
    if parts is not None and role == "user":
        rest: list[Any] = []
        for part in parts:
            if isinstance(part, dict) and cast(dict[str, Any], part).get("type") == "tool_result":
                p = cast(dict[str, Any], part)
                results.append(
                    {
                        "role": "tool",
                        "content": _normalize_content(p.get("content")),
                        "tool_call_id": p.get("tool_use_id"),
                    }
                )
            else:
                rest.append(part)
        parts = rest
        if results and not parts:
            return results

    out: dict[str, Any] = {
        "role": role,
        "content": _collapse(_dedupe_tool_calls(parts)) if parts is not None else content,
    }
    for key in ("tool_call_id", "name"):
        if msg.get(key) is not None:
            out[key] = msg[key]
    return [*results, out]


def normalize_messages(messages: list[Any], is_output: bool) -> list[Any]:
    """Bring LLM input / output messages to Laminar's shape:
    `{role, content}`, where content is a string or a list of `text`,
    `reasoning` and `tool_call` (`{id, name, arguments}`) parts, and a tool
    result is `{role: "tool", content, tool_call_id}`.

    Covers OpenAI chat (`tool_calls`), Responses API items (`function_call`,
    `function_call_output`, `reasoning`, `message`), LangChain (`args`),
    Anthropic (`tool_use`, `tool_result`, `thinking`), Gemini's `model` role
    and openinference's `message_content` wrappers. Inputs and outputs go
    through the same rules, so an assistant turn is identical in the call that
    produced it and in the next call's history (app-server dedups messages by
    hash).

    Consecutive Responses API items of one assistant turn (reasoning, calls,
    the assistant message) are merged into one assistant message.
    """
    out: list[Any] = []
    turn: list[Any] | None = None  # parts of the open Responses assistant turn
    turns: list[dict[str, Any]] = []

    def open_turn() -> list[Any]:
        nonlocal turn
        if turn is None:
            turn = []
            message = {"role": "assistant", "content": turn}
            out.append(message)
            turns.append(message)
        return turn

    for item in messages:
        if not isinstance(item, dict):
            out.append(item)
            turn = None
            continue
        it = cast(dict[str, Any], item)
        kind = it.get("type")
        if "role" not in it and (
            kind in _RESPONSES_CALL_TYPES
            or kind == "reasoning"
            or (isinstance(kind, str) and kind.endswith("_call"))
        ):
            open_turn().extend(_normalize_part(it))
            continue
        if kind in _RESPONSES_CALL_OUTPUT_TYPES:
            out.append(
                {
                    "role": "tool",
                    "content": _normalize_content(it.get("output")),
                    "tool_call_id": it.get("call_id"),
                }
            )
            turn = None
            continue
        if "role" in it or (is_output and ("content" in it or "tool_calls" in it)):
            normalized = _normalize_message(it, is_output)
            last = normalized[-1]
            if (
                len(normalized) == 1
                and last["role"] == "assistant"
                and (turn is not None or kind == "message")
            ):
                content = last["content"]
                if isinstance(content, list):
                    open_turn().extend(cast(list[Any], content))
                elif content is not None:
                    open_turn().extend(_normalize_part(content))
                continue
            out.extend(normalized)
            turn = None
            continue
        out.append(it)
        turn = None

    for message in turns:
        message["content"] = _collapse(_dedupe_tool_calls(message["content"]))
    return out
