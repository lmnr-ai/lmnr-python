"""Pure conversions from Braintrust log rows to Laminar span attributes.

A row is one span as Braintrust's background logger uploads it to `/logs3`
(merged, masked, JSON data): `span_attributes` (name, type), `input`,
`output`, `metadata`, `metrics`, `tags`, `scores`, `error`. Braintrust's LLM
integrations (`wrap_openai`, `wrap_anthropic`, `auto_instrument()`, ...)
record the request messages as `input`, the provider's response as `output`,
the model, provider, tools and request parameters as `metadata`, and token
counts as `metrics`. No Braintrust import here; `spans.py` calls into these.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, cast

from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_SYSTEM,
    GEN_AI_TOOL_DEFINITIONS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
)
from opentelemetry.util.types import AttributeValue

from lmnr.opentelemetry_lib.bridges.shared.attributes import (
    GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS,
    GEN_AI_USAGE_COST,
    LLM_USAGE_TOTAL_TOKENS,
    model_parameter_attributes,
)
from lmnr.opentelemetry_lib.bridges.shared.messages import normalize_messages
from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.langsmith_metadata import (
    LS_PROVIDER_ALIASES,
)
from lmnr.opentelemetry_lib.tracing.attributes import (
    ASSOCIATION_PROPERTIES,
    SESSION_ID,
    SPAN_INPUT,
    SPAN_OUTPUT,
    USER_ID,
)
from lmnr.sdk.utils import json_dumps

# Braintrust span types (`span_attributes.type`) recorded as LLM / TOOL spans;
# the rest (`function`, `task`, `eval`, `score`, ...) are DEFAULT.
LLM_SPAN_TYPES = frozenset({"llm"})
TOOL_SPAN_TYPES = frozenset({"tool"})

# Braintrust has no session or user field. These metadata keys are the
# conventional ones (the same LangSmith reads as a thread / user).
SESSION_METADATA_KEYS = ("session_id", "thread_id", "conversation_id")
USER_METADATA_KEY = "user_id"

# The Braintrust attributes Laminar keeps next to the converted ones.
BRAINTRUST_METADATA = "braintrust.metadata"
BRAINTRUST_METRICS = "braintrust.metrics"
BRAINTRUST_SCORES = "braintrust.scores"

# Metadata an LLM integration writes that becomes GenAI attributes.
_LLM_METADATA_KEYS = frozenset(
    {"model", "provider", "tools", "response_model", "invocation_params"}
)

# Braintrust's LangChain handler keeps the run's config metadata under
# `metadata`, next to its own keys (`braintrust`, `run_id`, ...); LangChain
# and LangGraph add theirs to it.
_LANGCHAIN_INTERNAL_PREFIXES = ("ls_", "lc_", "langgraph_", "checkpoint_", "__")
_LANGCHAIN_ROLES = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "developer": "developer",
    "tool": "tool",
    "function": "tool",
    # `ChatMessage` carries its own role.
    "chat": "user",
}

# `metrics` keys -> Laminar usage attributes. Braintrust's `prompt_tokens`
# already counts cached and cache-creation tokens (its Anthropic integration
# adds them up), and `completion_tokens` reasoning ones, like Laminar's.
_TOKEN_METRICS = (
    ("prompt_tokens", GEN_AI_USAGE_INPUT_TOKENS),
    ("completion_tokens", GEN_AI_USAGE_OUTPUT_TOKENS),
    ("tokens", LLM_USAGE_TOTAL_TOKENS),
    # The LangChain handler's copy of `tokens`.
    ("total_tokens", LLM_USAGE_TOTAL_TOKENS),
    ("prompt_cached_tokens", GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS),
    ("prompt_cache_creation_tokens", GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS),
    ("completion_reasoning_tokens", GEN_AI_USAGE_REASONING_OUTPUT_TOKENS),
)
# Timing metrics become the span's own start / end.
_TIME_METRICS = frozenset({"start", "end"})
_COST_METRIC = "estimated_cost"


def _dict(value: Any) -> dict[str, Any] | None:
    return cast(dict[str, Any], value) if isinstance(value, dict) else None


def _list(value: Any) -> list[Any] | None:
    return cast(list[Any], value) if isinstance(value, list) else None


def _number(value: Any) -> int | float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def is_langchain(metadata: Mapping[str, Any]) -> bool:
    """Whether Braintrust's LangChain handler recorded the span."""
    stamp = _dict(metadata.get("braintrust")) or {}
    name = stamp.get("integration_name")
    return isinstance(name, str) and name.startswith("langchain")


def span_type(braintrust_type: Any) -> str:
    if braintrust_type in LLM_SPAN_TYPES:
        return "LLM"
    if braintrust_type in TOOL_SPAN_TYPES:
        return "TOOL"
    return "DEFAULT"


# --- messages ----------------------------------------------------------------


def _is_choice(item: Any) -> bool:
    """An OpenAI chat choice (`{index, message, finish_reason}`), not a message."""
    entry = _dict(item)
    return entry is not None and "role" not in entry and _dict(entry.get("message")) is not None


def _langchain_message(message: dict[str, Any]) -> dict[str, Any]:
    """A LangChain message as Braintrust's LangChain handler logs it
    (`{type: "human" | "ai" | "tool", content, tool_calls, ...}`) as a
    `{role, content, ...}` dict; other dicts as they are."""
    kind = message.get("type")
    if "role" in message or not isinstance(kind, str) or kind not in _LANGCHAIN_ROLES:
        return message
    role = _LANGCHAIN_ROLES[kind]
    if kind == "chat" and isinstance(message.get("role"), str):
        role = message["role"]
    out: dict[str, Any] = {"role": role, "content": message.get("content")}
    tool_calls = _list(message.get("tool_calls"))
    if tool_calls:
        out["tool_calls"] = tool_calls
    if message.get("tool_call_id") is not None:
        out["tool_call_id"] = message["tool_call_id"]
    return out


def _messages(items: list[Any]) -> list[Any]:
    return [
        _langchain_message(cast(dict[str, Any], m)) if isinstance(m, dict) else m for m in items
    ]


def llm_input(value: Any) -> list[Any] | None:
    """An LLM span's input as a message list, before `normalize_messages`.

    Braintrust's integrations log the request messages themselves: OpenAI chat
    messages, Responses API items (with `instructions` as a leading system
    message), Anthropic messages (with `system` appended as a system message).
    The LangChain handler logs LangChain messages, one list per prompt of the
    batch (the first is used). Hand-written LLM spans may log a string or
    `{messages}` / `{prompt}`. Returns None for anything else; the caller
    keeps the raw input.
    """
    if isinstance(value, str):
        return [{"role": "user", "content": value}] if value else None
    listed = _list(value)
    if listed and all(isinstance(m, list) for m in listed):
        listed = cast(list[Any], listed[0])
    if listed is not None:
        if listed and all(isinstance(m, str) for m in listed):
            # LangChain completion models: one prompt string per batch item.
            return [{"role": "user", "content": listed[0]}]
        return _messages(listed) if listed and all(isinstance(m, dict) for m in listed) else None
    data = _dict(value)
    if data is None:
        return None
    messages = _list(data.get("messages"))
    if messages is not None:
        return _messages(messages)
    prompt = data.get("prompt")
    if isinstance(prompt, str) and prompt:
        return [{"role": "user", "content": prompt}]
    return None


def llm_output(value: Any) -> list[Any] | None:
    """An LLM span's output as a message list, before `normalize_messages`.

    Shapes: a list of OpenAI chat choices (`wrap_openai`, also its reduced
    stream), Responses API output items, an Anthropic message
    (`{role, content: [blocks], model, stop_reason}`), a message list, a
    `{choices}` completion or a string.
    """
    if isinstance(value, str):
        return [{"role": "assistant", "content": value}] if value else None
    listed = _list(value)
    data = _dict(value)
    if data is not None and "generations" in data:
        # The LangChain handler: `{generations: [[{message | text}]]}`.
        generations = _list(data["generations"]) or []
        first: Any = generations[0] if generations else []
        batch = cast(list[Any], first) if isinstance(first, list) else [first]
        messages: list[Any] = []
        for generation in batch:
            gen = _dict(generation) or {}
            message = _dict(gen.get("message"))
            if message is not None:
                messages.append({**_langchain_message(message), "role": "assistant"})
            elif isinstance(gen.get("text"), str):
                messages.append({"role": "assistant", "content": gen["text"]})
        return messages or None
    if listed is None and data is not None:
        listed = _list(data.get("choices"))
    if listed is not None:
        if not listed:
            return None
        if all(_is_choice(item) for item in listed):
            return [cast(dict[str, Any], item)["message"] for item in listed]
        if all(isinstance(item, dict) for item in listed):
            return _messages(listed)
        return None
    if data is None:
        return None
    if "role" in data or "tool_calls" in data:
        return [data]
    content = data.get("content")
    if isinstance(content, (str, list)):
        return [{"role": "assistant", "content": content}]
    return None


def _system_first(messages: list[Any]) -> list[Any]:
    """System messages before the conversation. Braintrust's Anthropic
    integrations append the request's `system` after the messages; Anthropic
    has no system messages inside a conversation, so moving them is safe."""
    system = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]
    if not system:
        return messages
    return [
        *system,
        *(m for m in messages if not (isinstance(m, dict) and m.get("role") == "system")),
    ]


def input_attributes(
    braintrust_type: Any, value: Any, metadata: Mapping[str, Any] | None = None
) -> dict[str, AttributeValue]:
    """`gen_ai.input.messages` for an LLM span with a recognized input,
    `lmnr.span.input` otherwise. `metadata.instructions` is a Responses call's
    system prompt, which the JS wrapper keeps out of `input`."""
    if value is None:
        return {}
    row_metadata = metadata or {}
    if braintrust_type in LLM_SPAN_TYPES:
        messages = llm_input(value)
        if messages is not None and row_metadata.get("provider") == "anthropic":
            messages = _system_first(messages)
        instructions = row_metadata.get("instructions")
        if (
            messages
            and isinstance(instructions, str)
            and instructions
            and not (isinstance(messages[0], dict) and messages[0].get("role") == "system")
        ):
            messages = [{"role": "system", "content": instructions}, *messages]
        if messages is not None:
            return {GEN_AI_INPUT_MESSAGES: json_dumps(normalize_messages(messages, False))}
    return {SPAN_INPUT: json_dumps(value)}


def output_attributes(braintrust_type: Any, value: Any) -> dict[str, AttributeValue]:
    """`gen_ai.output.messages` for an LLM span with a recognized output,
    `lmnr.span.output` otherwise."""
    if value is None:
        return {}
    if braintrust_type in LLM_SPAN_TYPES:
        messages = llm_output(value)
        if messages is not None:
            return {GEN_AI_OUTPUT_MESSAGES: json_dumps(normalize_messages(messages, True))}
    return {SPAN_OUTPUT: json_dumps(value)}


# --- model, provider, usage --------------------------------------------------


def llm_attributes(
    metadata: Mapping[str, Any], output: Any
) -> tuple[dict[str, AttributeValue], dict[str, Any]]:
    """Model, provider, tool definitions and request parameters of an LLM
    span, from the metadata Braintrust's integrations write; and the
    metadata left over."""
    out: dict[str, AttributeValue] = {}
    params = _dict(metadata.get("invocation_params"))
    model = metadata.get("model")
    response_model = metadata.get("response_model")
    requested = (params or {}).get("model") or (params or {}).get("model_name")
    if isinstance(requested, str) and requested:
        # The LangChain handler: `model` is the one that answered.
        model, response_model = requested, model
    if isinstance(model, str) and model:
        out[GEN_AI_REQUEST_MODEL] = model
    if not isinstance(response_model, str):
        # Anthropic's message (the output) names the model that answered.
        response_model = (_dict(output) or {}).get("model")
    if isinstance(response_model, str) and response_model:
        out[GEN_AI_RESPONSE_MODEL] = response_model
    provider = metadata.get("provider")
    if isinstance(provider, str) and provider:
        out[GEN_AI_SYSTEM] = LS_PROVIDER_ALIASES.get(provider, provider)
    tools = metadata.get("tools")
    if isinstance(tools, list) and tools:
        out[GEN_AI_TOOL_DEFINITIONS] = json_dumps(tools)
    # The request parameters: the wrappers log them as metadata, the
    # LangChain handler as `invocation_params`.
    if params is not None:
        mapped, _ = model_parameter_attributes(params)
        out.update(mapped)
    mapped, rest = model_parameter_attributes(
        {k: v for k, v in metadata.items() if k not in _LLM_METADATA_KEYS}
    )
    for key, value in mapped.items():
        _ = out.setdefault(key, value)
    return out, rest or {}


def metrics_attributes(metrics: Mapping[str, Any]) -> dict[str, AttributeValue]:
    """Token counts and cost from `metrics`; other metrics (time to first
    token, ...) are kept as `braintrust.metrics`."""
    out: dict[str, AttributeValue] = {}
    rest: dict[str, Any] = {}
    token_keys = {key for key, _ in _TOKEN_METRICS}
    for key, attr in _TOKEN_METRICS:
        value = _number(metrics.get(key))
        if value is not None:
            out[attr] = int(value)
    if LLM_USAGE_TOTAL_TOKENS not in out and (
        GEN_AI_USAGE_INPUT_TOKENS in out or GEN_AI_USAGE_OUTPUT_TOKENS in out
    ):
        out[LLM_USAGE_TOTAL_TOKENS] = cast(int, out.get(GEN_AI_USAGE_INPUT_TOKENS, 0)) + cast(
            int, out.get(GEN_AI_USAGE_OUTPUT_TOKENS, 0)
        )
    cost = _number(metrics.get(_COST_METRIC))
    if cost is not None:
        out[GEN_AI_USAGE_COST] = float(cost)
    for key, value in metrics.items():
        if key not in token_keys and key not in _TIME_METRICS and key != _COST_METRIC:
            rest[key] = value
    if rest:
        out[BRAINTRUST_METRICS] = json_dumps(rest)
    return out


# --- session, user, tags, metadata -------------------------------------------


def _text(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str) and value:
        return value
    return None


def association_attributes(
    metadata: Mapping[str, Any], tags: Any, trace_metadata: bool
) -> tuple[dict[str, AttributeValue], dict[str, Any]]:
    """Session, user, tags and, when `trace_metadata`, Laminar trace metadata;
    and the metadata left over.

    Braintrust has no session or user field; the conventional metadata keys
    (`session_id` / `thread_id` / `conversation_id`, `user_id`) become
    Laminar's on any span. Tags (Braintrust only allows them on root spans)
    become Laminar tags. A root span's metadata is what Braintrust filters
    traces by, so it becomes Laminar trace metadata.
    """
    out: dict[str, AttributeValue] = {}
    # The user's metadata. For the LangChain handler, the run's config
    # metadata, without what LangChain and LangGraph add.
    user_metadata = (
        {
            k: v
            for k, v in (_dict(metadata.get("metadata")) or {}).items()
            if not k.startswith(_LANGCHAIN_INTERNAL_PREFIXES)
        }
        if is_langchain(metadata)
        else dict(metadata)
    )
    for key in SESSION_METADATA_KEYS:
        if session_id := _text(user_metadata.get(key)):
            out[f"{ASSOCIATION_PROPERTIES}.{SESSION_ID}"] = session_id
            break
    if user_id := _text(user_metadata.get(USER_METADATA_KEY)):
        out[f"{ASSOCIATION_PROPERTIES}.{USER_ID}"] = user_id
    rest = dict(user_metadata)
    for key in (*SESSION_METADATA_KEYS, USER_METADATA_KEY):
        _ = rest.pop(key, None)

    if isinstance(tags, list):
        kept = [t for t in cast(list[Any], tags) if isinstance(t, str) and t]
        if kept := list(dict.fromkeys(kept)):
            out[f"{ASSOCIATION_PROPERTIES}.tags"] = kept

    if trace_metadata:
        for key, value in rest.items():
            if value is None:
                continue
            out[f"{ASSOCIATION_PROPERTIES}.metadata.{key}"] = (
                value if isinstance(value, (str, bool, int, float)) else json_dumps(value)
            )
        rest = {}
    return out, rest


# --- tools --------------------------------------------------------------------


def tool_attributes(
    braintrust_type: Any, name: str, metadata: Mapping[str, Any]
) -> dict[str, AttributeValue]:
    """A tool span's identity, as Laminar's own instrumentations record it,
    so consumers that key TOOL spans by these (lmnr-atif) find them."""
    if braintrust_type not in TOOL_SPAN_TYPES:
        return {}
    out: dict[str, AttributeValue] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.type": "function",
    }
    tool_call_id = metadata.get("tool_call_id")
    if isinstance(tool_call_id, str) and tool_call_id:
        out["gen_ai.tool.call.id"] = tool_call_id
    return out


# --- errors -------------------------------------------------------------------

_EXCEPTION_LINE = re.compile(r"^([A-Za-z_][\w.]*)(?::\s?(.*))?$", re.DOTALL)
# A traceback's header, also an exception group's (`+ Exception Group
# Traceback`, its lines prefixed with `|`).
_TRACEBACK_HEADER = re.compile(r"^(\+ Exception Group )?Traceback \(most recent call last\)")
_GROUP_LINE = re.compile(r"^\s*\| ?(.*)$")


def _traceback_exception(lines: list[str]) -> list[str]:
    """The exception lines of a Python traceback: after the last header (a
    chained exception's traceback comes first), its first unindented line
    after the indented frames is `Type: message` (or `Type`), and every line
    after it is the rest of a multi-line message or an `add_note` note. An
    exception group's block is its `|` lines, before its sub-exceptions."""
    start = max(i for i, line in enumerate(lines) if _TRACEBACK_HEADER.match(line.strip()))
    block = lines[start + 1 :]
    if lines[start].strip().startswith("+"):
        group: list[str] = []
        for line in block:
            if (match := _GROUP_LINE.match(line)) is None:
                break
            group.append(match.group(1))
        block = group
    for i, line in enumerate(block):
        if not line[:1].isspace():
            return block[i:]
    return lines[-1:]


def exception_attributes(error: Any) -> dict[str, AttributeValue]:
    """An `exception` event's attributes from a row's `error`.

    Python's `@traced` records the formatted traceback, which ends with the
    exception: `Type: message` (or just `Type` for an exception without a
    message), then the rest of a multi-line message and any notes. JS
    records the error's message, or its stack, which starts with
    `Type: message` (or `Type`) before its `at ...` frames. Anything else is
    the message.
    """
    if not isinstance(error, str):
        return {"exception.type": "Error", "exception.message": json_dumps(error)}
    text = error.strip()
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return {"exception.type": "Error", "exception.message": ""}
    rest: list[str] = []
    if _TRACEBACK_HEADER.match(lines[0]):
        head, *rest = _traceback_exception(lines)
        is_stack = True
    else:
        head = lines[0]
        is_stack = len(lines) > 1 and lines[1].strip().startswith("at ")
    head = head.strip()
    exc_type, message = "Error", head
    if match := _EXCEPTION_LINE.match(head):
        if match.group(2) is not None:
            exc_type, message = match.group(1), match.group(2).strip()
        elif is_stack:
            # A bare type name is one only in a stack; alone it is a message.
            exc_type, message = match.group(1), ""
    message = "\n".join([message, *rest]).strip()
    out: dict[str, AttributeValue] = {"exception.type": exc_type, "exception.message": message}
    if len(lines) > 1:
        out["exception.stacktrace"] = text
    return out


def error_status_message(error: Any) -> str:
    attributes = exception_attributes(error)
    if not attributes["exception.message"]:
        return str(attributes["exception.type"])
    return f"{attributes['exception.type']}: {attributes['exception.message']}"
