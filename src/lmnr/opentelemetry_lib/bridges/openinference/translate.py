"""openinference span attributes -> Laminar's. Pure functions; no span state.

The input is the attributes of a finished span as openinference wrote them
(any instrumentor, `arize-otel` / `arize-phoenix-otel` tracers, manual
`OITracer` spans). The output is what to set on Laminar's copy, with None for
the keys to remove from it. Same rules as the TS bridge's `translate.ts`.
"""

from __future__ import annotations

from typing import Any, TypeAlias, cast

from opentelemetry.sdk.trace import Event, ReadableSpan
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
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue

from lmnr.opentelemetry_lib.bridges.shared.attributes import (
    GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS,
    GEN_AI_USAGE_COST,
    GEN_AI_USAGE_INPUT_COST,
    GEN_AI_USAGE_OUTPUT_COST,
    LLM_USAGE_TOTAL_TOKENS,
    model_parameter_attributes,
)
from lmnr.opentelemetry_lib.bridges.shared.messages import normalize_messages
from lmnr.opentelemetry_lib.bridges.shared.openinference import (
    OI_COST_COMPLETION,
    OI_COST_PROMPT,
    OI_COST_TOTAL,
    OI_EMBEDDING_INVOCATION_PARAMETERS,
    OI_EMBEDDING_MODEL_NAME,
    OI_INPUT_MIME_TYPE,
    OI_INPUT_VALUE,
    OI_LLM_CHOICES,
    OI_LLM_INPUT_MESSAGES,
    OI_LLM_INVOCATION_PARAMETERS,
    OI_LLM_MODEL_NAME,
    OI_LLM_OUTPUT_MESSAGES,
    OI_LLM_PROMPTS,
    OI_LLM_PROVIDER,
    OI_LLM_REQUEST_MODEL_NAME,
    OI_LLM_RESPONSE_MODEL_NAME,
    OI_LLM_SYSTEM,
    OI_LLM_TOOLS,
    OI_METADATA,
    OI_MIME_TYPE_TEXT,
    OI_OUTPUT_MIME_TYPE,
    OI_OUTPUT_VALUE,
    OI_RETRIEVAL_DOCUMENTS,
    OI_SESSION_ID,
    OI_SPAN_KIND,
    OI_TAGS,
    OI_TOKEN_CACHE_READ,
    OI_TOKEN_CACHE_WRITE,
    OI_TOKEN_COMPLETION,
    OI_TOKEN_PROMPT,
    OI_TOKEN_REASONING,
    OI_TOKEN_TOTAL,
    OI_USER_ID,
    oi_collect_indexed,
    oi_message_to_genai,
    oi_tool_to_genai,
    parse_json,
)
from lmnr.opentelemetry_lib.tracing.attributes import (
    ASSOCIATION_PROPERTIES,
    SESSION_ID,
    SPAN_INPUT,
    SPAN_OUTPUT,
    SPAN_TYPE,
    USER_ID,
)
from lmnr.sdk.log import get_default_logger
from lmnr.sdk.utils import json_dumps

logger = get_default_logger(__name__)

# Attributes to set on Laminar's copy; None removes the key from the copy (a
# value already carried by the Laminar attribute it was converted to).
Translated: TypeAlias = dict[str, AttributeValue | None]

# openinference.span.kind -> Laminar span type. Everything else (CHAIN, AGENT,
# RETRIEVER, RERANKER, GUARDRAIL, EVALUATOR, PROMPT, UNKNOWN) is DEFAULT.
_SPAN_TYPES = {"LLM": "LLM", "EMBEDDING": "LLM", "TOOL": "TOOL"}

# `llm.provider` / `llm.system` values -> Laminar's price providers, where
# they differ. `llm.system` is checked first only for `vertexai`, the one
# value `llm.provider` (`google`) can't tell apart from Gemini.
_PROVIDER_ALIASES = {
    "google": "gemini",
    "vertexai": "vertex_ai",
    "aws": "bedrock",
    "amazon": "bedrock",
    "mistralai": "mistral",
}

_TOKEN_ATTRIBUTES = (
    (OI_TOKEN_PROMPT, GEN_AI_USAGE_INPUT_TOKENS),
    (OI_TOKEN_COMPLETION, GEN_AI_USAGE_OUTPUT_TOKENS),
    (OI_TOKEN_TOTAL, LLM_USAGE_TOTAL_TOKENS),
    (OI_TOKEN_CACHE_READ, GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS),
    (OI_TOKEN_CACHE_WRITE, GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS),
    (OI_TOKEN_REASONING, GEN_AI_USAGE_REASONING_OUTPUT_TOKENS),
)
_COST_ATTRIBUTES = (
    (OI_COST_PROMPT, GEN_AI_USAGE_INPUT_COST),
    (OI_COST_COMPLETION, GEN_AI_USAGE_OUTPUT_COST),
    (OI_COST_TOTAL, GEN_AI_USAGE_COST),
)


def _number(value: Any) -> int | float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def _provider(attrs: dict[str, AttributeValue]) -> str | None:
    system = attrs.get(OI_LLM_SYSTEM)
    if isinstance(system, str) and system.lower() == "vertexai":
        return _PROVIDER_ALIASES["vertexai"]
    for key in (OI_LLM_PROVIDER, OI_LLM_SYSTEM):
        value = attrs.get(key)
        if isinstance(value, str) and value and value.lower() != "unknown":
            return _PROVIDER_ALIASES.get(value.lower(), value.lower())
    return None


def _drop_family(attrs: dict[str, AttributeValue], prefix: str, out: Translated) -> None:
    for key in attrs:
        if key.startswith(prefix + "."):
            out[key] = None


def _convert_model_parameters(
    attrs: dict[str, AttributeValue], key: str, out: Translated, drop_tools: bool = False
) -> None:
    """Request attributes from `key`'s parameters. Only the parameters with
    no request attribute stay in it; `tools` goes too when `drop_tools` (the
    JS instrumentors copy the tool definitions there)."""
    mapped, rest = model_parameter_attributes(parse_json(attrs.get(key)))
    out.update(mapped)
    if rest is None:
        return
    dropped = drop_tools and rest.pop("tools", None) is not None
    if mapped or dropped:
        out[key] = json_dumps(rest) if rest else None


def _usage(attrs: dict[str, AttributeValue], out: Translated) -> None:
    """Token counts and costs. openinference's prompt count already includes
    cached tokens (`prompt_details` is a breakdown of it), which is what
    `gen_ai.usage.input_tokens` means to app-server."""
    for source, target in (*_TOKEN_ATTRIBUTES, *_COST_ATTRIBUTES):
        value = _number(attrs.get(source))
        if value is not None:
            out[target] = value
            out[source] = None
    if LLM_USAGE_TOTAL_TOKENS not in out and (
        GEN_AI_USAGE_INPUT_TOKENS in out or GEN_AI_USAGE_OUTPUT_TOKENS in out
    ):
        out[LLM_USAGE_TOTAL_TOKENS] = cast(
            int | float, out.get(GEN_AI_USAGE_INPUT_TOKENS) or 0
        ) + cast(int | float, out.get(GEN_AI_USAGE_OUTPUT_TOKENS) or 0)


def _messages(attrs: dict[str, AttributeValue], prefix: str) -> list[Any]:
    return [oi_message_to_genai(m) for m in oi_collect_indexed(attrs, prefix)]


def _texts(attrs: dict[str, AttributeValue], prefix: str, role: str, field: str) -> list[Any]:
    """Completions API prompts (`llm.prompts.N.prompt.text`) or choices
    (`llm.choices.N.completion.text`) as messages."""
    messages: list[Any] = []
    for item in oi_collect_indexed(attrs, prefix):
        inner = item.get(field)
        text = cast(dict[str, Any], inner).get("text") if isinstance(inner, dict) else None
        if isinstance(text, str):
            messages.append({"role": role, "content": text})
    return messages


def _llm(attrs: dict[str, AttributeValue], out: Translated) -> tuple[bool, bool]:
    """Model, provider, parameters, usage, messages and tool definitions of
    an LLM / EMBEDDING span. Returns whether input / output messages were
    written."""
    request_model = attrs.get(OI_LLM_REQUEST_MODEL_NAME)
    response_model = attrs.get(OI_LLM_RESPONSE_MODEL_NAME)
    model = attrs.get(OI_LLM_MODEL_NAME) or attrs.get(OI_EMBEDDING_MODEL_NAME)
    for key, value in (
        (GEN_AI_REQUEST_MODEL, request_model or model),
        (GEN_AI_RESPONSE_MODEL, response_model or model),
    ):
        if isinstance(value, str) and value:
            out[key] = value
    for key in (
        OI_LLM_MODEL_NAME,
        OI_LLM_REQUEST_MODEL_NAME,
        OI_LLM_RESPONSE_MODEL_NAME,
        OI_EMBEDDING_MODEL_NAME,
    ):
        if isinstance(attrs.get(key), str) and GEN_AI_REQUEST_MODEL in out:
            out[key] = None
    if provider := _provider(attrs):
        out[GEN_AI_SYSTEM] = provider
    tools = [t for t in (oi_tool_to_genai(t) for t in oi_collect_indexed(attrs, OI_LLM_TOOLS)) if t]
    if tools:
        out[GEN_AI_TOOL_DEFINITIONS] = json_dumps(tools)
        _drop_family(attrs, OI_LLM_TOOLS, out)
    _convert_model_parameters(attrs, OI_LLM_INVOCATION_PARAMETERS, out, drop_tools=bool(tools))
    _convert_model_parameters(attrs, OI_EMBEDDING_INVOCATION_PARAMETERS, out)
    _usage(attrs, out)

    inputs = _messages(attrs, OI_LLM_INPUT_MESSAGES) or _texts(
        attrs, OI_LLM_PROMPTS, "user", "prompt"
    )
    if inputs:
        out[GEN_AI_INPUT_MESSAGES] = json_dumps(normalize_messages(inputs, False))
        _drop_family(attrs, OI_LLM_INPUT_MESSAGES, out)
        _drop_family(attrs, OI_LLM_PROMPTS, out)
    outputs = _messages(attrs, OI_LLM_OUTPUT_MESSAGES) or _texts(
        attrs, OI_LLM_CHOICES, "assistant", "completion"
    )
    if outputs:
        out[GEN_AI_OUTPUT_MESSAGES] = json_dumps(normalize_messages(outputs, True))
        _drop_family(attrs, OI_LLM_OUTPUT_MESSAGES, out)
        _drop_family(attrs, OI_LLM_CHOICES, out)
    return bool(inputs), bool(outputs)


def _payload(value: AttributeValue | None, mime_type: AttributeValue | None) -> str | None:
    """`input.value` / `output.value` as Laminar's `lmnr.span.input/output`,
    which app-server parses as JSON. A `text/plain` value is encoded as a JSON
    string, so `"42"` stays text."""
    if value is None:
        return None
    if mime_type == OI_MIME_TYPE_TEXT or not isinstance(value, str):
        return json_dumps(value)
    return value


def _documents(attrs: dict[str, AttributeValue], prefix: str) -> list[Any]:
    documents: list[Any] = []
    for item in oi_collect_indexed(attrs, prefix):
        document = item.get("document", item)
        if isinstance(document, dict):
            doc = dict(cast(dict[str, Any], document))
            if "metadata" in doc:
                doc["metadata"] = parse_json(doc["metadata"])
            documents.append(doc)
    return documents


def _io(
    attrs: dict[str, AttributeValue], out: Translated, has_input: bool, has_output: bool
) -> None:
    """`input.value` / `output.value` -> `lmnr.span.input` / `output`, unless
    GenAI messages already carry the payload. The raw value is dropped either
    way: on LLM spans it is the whole request / response, which the messages,
    tool definitions and request attributes replace."""
    for value_key, mime_key, messages_written, target in (
        (OI_INPUT_VALUE, OI_INPUT_MIME_TYPE, has_input, SPAN_INPUT),
        (OI_OUTPUT_VALUE, OI_OUTPUT_MIME_TYPE, has_output, SPAN_OUTPUT),
    ):
        if value_key not in attrs:
            continue
        if not messages_written and target not in attrs:
            payload = _payload(attrs.get(value_key), attrs.get(mime_key))
            if payload is None:
                continue
            out[target] = payload
        out[value_key] = None
        if mime_key in attrs:
            out[mime_key] = None
    # Retriever spans that record documents but no output value.
    if SPAN_OUTPUT not in out and OI_OUTPUT_VALUE not in attrs:
        documents = _documents(attrs, OI_RETRIEVAL_DOCUMENTS)
        if documents:
            out[SPAN_OUTPUT] = json_dumps(documents)
            _drop_family(attrs, OI_RETRIEVAL_DOCUMENTS, out)


def _association_properties(attrs: dict[str, AttributeValue], out: Translated) -> None:
    """`using_session` / `using_user` / `using_metadata` / `using_tags` (and
    their TS `setSession` / ... counterparts) as Laminar association
    properties. The raw attributes stay."""
    for source, target in ((OI_SESSION_ID, SESSION_ID), (OI_USER_ID, USER_ID)):
        value = attrs.get(source)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        if isinstance(value, str) and value:
            out[f"{ASSOCIATION_PROPERTIES}.{target}"] = value
    tags = attrs.get(OI_TAGS)
    if isinstance(tags, str):
        tags = cast(AttributeValue, parse_json(tags))
    if isinstance(tags, (list, tuple)):
        tag_list = [str(t) for t in cast(list[Any], tags) if t is not None]
        if tag_list:
            out[f"{ASSOCIATION_PROPERTIES}.tags"] = list(dict.fromkeys(tag_list))
    metadata = parse_json(attrs.get(OI_METADATA))
    if isinstance(metadata, dict):
        for key, value in cast(dict[str, Any], metadata).items():
            if value is None:
                continue
            out[f"{ASSOCIATION_PROPERTIES}.metadata.{key}"] = (
                value if isinstance(value, (str, bool, int, float)) else json_dumps(value)
            )


def translate_attributes(attrs: dict[str, AttributeValue]) -> Translated:
    """Laminar attributes for an openinference span's attributes, plus None
    for the keys to drop from Laminar's copy. Never raises; a span it can't
    read gets no translation."""
    out: Translated = {}
    if not attrs:
        return out
    try:
        kind = attrs.get(OI_SPAN_KIND)
        kind = kind.upper() if isinstance(kind, str) else None
        has_input = has_output = False
        if kind in _SPAN_TYPES:
            out[SPAN_TYPE] = _SPAN_TYPES[kind]
        if kind in ("LLM", "EMBEDDING"):
            has_input, has_output = _llm(attrs, out)
        elif kind is not None:
            # Keep app-server from typing a span LLM because it carries a
            # model name (an AGENT span with `llm.model_name`, say).
            _ = out.setdefault(SPAN_TYPE, "DEFAULT")
        _io(attrs, out, has_input, has_output)
        _association_properties(attrs, out)
    except Exception:
        logger.debug("openinference attribute translation failed", exc_info=True)
        return {}
    # Keys the span never had need no removal.
    return {k: v for k, v in out.items() if v is not None or k in attrs}


def error_event(span: ReadableSpan) -> Event | None:
    """An `exception` event for a failed span that has none. Laminar marks a
    span failed only by that event; openinference instrumentors usually
    record one, but a span can also just end with ERROR status."""
    if span.status.status_code != StatusCode.ERROR:
        return None
    if any(event.name == "exception" for event in span.events):
        return None
    return Event(
        name="exception",
        attributes={
            "exception.type": "Error",
            "exception.message": span.status.description or "",
        },
        timestamp=span.end_time,
    )
