"""OpenInference semantic conventions: attribute names and the helpers that
read openinference's flat, indexed attribute layout.

openinference (Arize's instrumentations, also emitted by `arize-otel`,
`arize-phoenix-otel` and some LiteLLM callbacks) flattens nested values into
dotted keys with numeric indices: `llm.input_messages.0.message.role`,
`llm.output_messages.0.message.contents.1.message_content.text`,
`llm.tools.0.tool.json_schema`. The names below are the public spec
(`openinference-semantic-conventions`), duplicated so no bridge needs the
package installed.
"""

from __future__ import annotations

import json
from typing import Any, TypeAlias, cast

from opentelemetry.util.types import AttributeValue

OI_SPAN_KIND = "openinference.span.kind"
OI_INPUT_VALUE = "input.value"
OI_INPUT_MIME_TYPE = "input.mime_type"
OI_OUTPUT_VALUE = "output.value"
OI_OUTPUT_MIME_TYPE = "output.mime_type"
OI_MIME_TYPE_TEXT = "text/plain"

OI_LLM_MODEL_NAME = "llm.model_name"
OI_LLM_REQUEST_MODEL_NAME = "llm.request.model_name"
OI_LLM_RESPONSE_MODEL_NAME = "llm.response.model_name"
OI_LLM_PROVIDER = "llm.provider"
OI_LLM_SYSTEM = "llm.system"
OI_LLM_INVOCATION_PARAMETERS = "llm.invocation_parameters"
OI_LLM_INPUT_MESSAGES = "llm.input_messages"
OI_LLM_OUTPUT_MESSAGES = "llm.output_messages"
OI_LLM_PROMPTS = "llm.prompts"
OI_LLM_CHOICES = "llm.choices"
OI_LLM_TOOLS = "llm.tools"
OI_TOKEN_PROMPT = "llm.token_count.prompt"
OI_TOKEN_COMPLETION = "llm.token_count.completion"
OI_TOKEN_TOTAL = "llm.token_count.total"
OI_TOKEN_CACHE_READ = "llm.token_count.prompt_details.cache_read"
OI_TOKEN_CACHE_WRITE = "llm.token_count.prompt_details.cache_write"
OI_TOKEN_REASONING = "llm.token_count.completion_details.reasoning"
OI_COST_PROMPT = "llm.cost.prompt"
OI_COST_COMPLETION = "llm.cost.completion"
OI_COST_TOTAL = "llm.cost.total"

OI_EMBEDDING_MODEL_NAME = "embedding.model_name"
OI_EMBEDDING_INVOCATION_PARAMETERS = "embedding.invocation_parameters"
OI_RETRIEVAL_DOCUMENTS = "retrieval.documents"

OI_SESSION_ID = "session.id"
OI_USER_ID = "user.id"
OI_METADATA = "metadata"
OI_TAGS = "tag.tags"

# openinference.span.kind values that mean "LLM call".
OI_LLM_SPAN_KINDS = {"LLM"}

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


def parse_json(raw: Any) -> Any:
    """`raw` parsed as JSON when it is a JSON string, else `raw`."""
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw
