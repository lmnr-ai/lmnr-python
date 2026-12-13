from collections import defaultdict
from collections.abc import Sequence
from typing import Any, cast

import pydantic
from google.genai import types
from google.genai._common import BaseModel
from typing_extensions import TypedDict, TypeVar

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.shared.utils import (
    dont_throw,
    to_dict,
)
from lmnr.sdk.log import get_default_logger

logger = get_default_logger(__name__)
T = TypeVar("T")


class ProcessChunkResult(TypedDict):
    role: str
    model_version: str | None


def merge_text_parts(
    parts: Sequence[types.PartDict | types.File | types.Part | str],
) -> list[types.Part]:
    if not parts:
        return []

    merged_parts: list[types.Part] = []
    accumulated_text = ""

    for part in parts:
        # Handle string input - treat as text
        if isinstance(part, str):
            accumulated_text += part
        # Handle File objects - they are not text, so don't merge
        elif isinstance(part, types.File):
            # Flush any accumulated text first
            if accumulated_text:
                merged_parts.append(types.Part(text=accumulated_text))
                accumulated_text = ""
            merged_parts.append(
                types.Part(
                    file_data=types.FileData(
                        display_name=part.display_name, file_uri=part.uri, mime_type=part.mime_type
                    )
                )
            )
        # Handle Part and PartDict (dicts)
        else:
            part_dict = to_dict(cast(dict[str, Any] | BaseModel, part))

            # Check if this is a text part
            if part_dict.get("text") is not None:
                accumulated_text += cast(str, part_dict.get("text") or "")
            else:
                # Non-text part (inline_data, function_call, etc.)
                # Flush any accumulated text first
                if accumulated_text:
                    merged_parts.append(types.Part(text=accumulated_text))
                    accumulated_text = ""

                # Add the non-text part as-is
                if isinstance(part, types.Part):
                    merged_parts.append(part)
                elif isinstance(part, dict):  # pyright: ignore[reportUnnecessaryIsInstance]
                    # Convert dict to Part object
                    merged_parts.append(types.Part(**part_dict))

    # Don't forget to add any remaining accumulated text
    if accumulated_text:
        merged_parts.append(types.Part(text=accumulated_text))

    return merged_parts


# state of the generation being streamed, kept in the aggregated usage
_CURRENT = "_current_generation_"
_FINISHED = _CURRENT + "finished"
_CONTINUATION = _CURRENT + "continuation"


def _start_new_generation(usage: dict[str, int]) -> None:
    for key in [k for k in usage if k.startswith(_CURRENT)]:
        del usage[key]


@dont_throw
def process_stream_chunk(
    chunk: types.GenerateContentResponse,
    existing_role: str,
    existing_model_version: str | None,
    # ============================== #
    # mutable states, passed by reference
    aggregated_usage_metadata: defaultdict[str, int],
    final_parts: list[types.Part | None],
    # ============================== #
) -> ProcessChunkResult:
    role = existing_role
    model_version = existing_model_version

    if chunk.model_version:
        model_version = chunk.model_version

    usage = aggregated_usage_metadata
    # Currently gemini throws an error if you pass more than one candidate
    # with streaming
    candidate = chunk.candidates[0] if chunk.candidates else None
    if candidate and candidate.content:
        if usage.get(_FINISHED) and not usage.get(_CONTINUATION) and any(
            p
            and p.model_dump(exclude_none=True, exclude={"thought_signature", "thought"})
            not in ({}, {"text": ""})
            for p in candidate.content.parts or []
        ):
            _start_new_generation(usage)
        final_parts += candidate.content.parts or []
        role = candidate.content.role or role
    if chunk.usage_metadata:
        usage_dict = to_dict(chunk.usage_metadata)
        # or 0, not .get(key, 0), because sometimes the value is explicitly None
        prompt = usage_dict.get("prompt_token_count") or 0
        current_prompt = usage.get(_CURRENT + "prompt_token_count") or 0
        # AFC streams several billed generations, usage is cumulative within
        # one. A different prompt count (the last chunk may be less by 1) or
        # output counts that went down (missing ones don't count) mean a new
        # generation
        # a missing/zero prompt count is a placeholder (the real one may follow),
        # until then the prompt is implied by the total
        reference = current_prompt or usage.get(_CURRENT + "implied_prompt", 0)
        prompt_jump = bool(prompt and reference and abs(prompt - reference) > 1)
        slack = int(0 < prompt < current_prompt)
        went_down = any(
            (usage_dict.get(key) or float("inf"))
            < usage.get(_CURRENT + key, 0) - (slack if key == "total_token_count" else 0)
            for key in ("candidates_token_count", "total_token_count")
        )
        if prompt_jump or went_down:
            if usage.get(_CONTINUATION) and not went_down:
                # after a continuation token the SDK sums the usage of the hops
                del usage[_CONTINUATION]
                usage["prompt_token_count"] -= current_prompt
            else:
                _start_new_generation(usage)
            current_prompt = 0
        # prompt token count is sent in every chunk
        # (and is less by 1 in the last chunk, so we set it once per generation)
        if not current_prompt:
            usage["prompt_token_count"] = usage.get("prompt_token_count", 0) + prompt
            usage[_CURRENT + "prompt_token_count"] = prompt
            total, output, thoughts = map(usage_dict.get, ("total_token_count", "candidates_token_count", "thoughts_token_count"))
            usage[_CURRENT + "implied_prompt"] = (
                max(total - output - (thoughts or 0), 0) if None not in (total, output) else 0
            )
        # cumulative within a generation: keep the last value, sum generations
        for key in (
            "candidates_token_count",
            "thoughts_token_count",
            "total_token_count",
            "cached_content_token_count",
        ):
            value = usage_dict.get(key)
            if value is not None:
                usage[key] = usage.get(key, 0) - usage.get(_CURRENT + key, 0) + value
                usage[_CURRENT + key] = value
    if candidate:
        usage[_FINISHED] = usage.get(_FINISHED) or int(bool(candidate.finish_reason))
        # a finished generation can't be continued by the SDK
        usage[_CONTINUATION] = int(
            not candidate.finish_reason
            and bool(usage.get(_CONTINUATION) or candidate.continuation_token)
        )
    return ProcessChunkResult(
        role=role,
        model_version=model_version,
    )


def is_model_valid(obj: Any, model: BaseModel) -> bool:
    try:
        _validated_model = model.model_validate(obj)
        return True
    except Exception:
        return False


def strip_none_values(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        k: strip_none_values(v) if isinstance(v, dict) else v  # pyright: ignore[reportUnknownArgumentType]
        for k, v in obj.items()
        if v is not None
    }


def model_to_json_safe_dict(model: pydantic.BaseModel, **kwargs: Any) -> dict[str, Any]:
    """Dump a pydantic model to a dict safe to hand to `json_dumps`.

    Deliberately `mode="python"` rather than `mode="json"`: google-genai's models
    set `ser_json_bytes="base64"`, which is pydantic's URL-SAFE alphabet, so json
    mode emits `-`/`_`. Consumers decode with `base64.b64decode`, which defaults
    to `validate=False` and silently DROPS the out-of-alphabet characters instead
    of raising — every following byte shifts and an image decodes to garbage.
    Python mode keeps `bytes` intact so `json_dumps` encodes them as standard
    base64 on the way out.

    `mode="json"` cannot be kept here, and the alternatives were checked:
    pydantic offers no standard-base64 setting (`ser_json_bytes` takes only
    `"base64"` (URL-safe) / `"hex"` / `"utf8"`, and `utf8` raises on binary), a
    per-call `context=` does not reach it, `TypeAdapter(config=...)` is rejected
    for BaseModel types, and repairing the alphabet after the fact would have to
    guess which strings came from bytes — a blind `-`/`_` swap corrupts ordinary
    text like "well-known B-tree".

    Python mode is also strictly MORE robust than json mode for the `Any`-typed
    `function_call.args` / `function_response.response` fields: json mode RAISES
    `PydanticSerializationError` on a value it doesn't recognise, and since the
    callers are `@dont_throw`, that dropped the entire `gen_ai.input.messages`
    attribute — every message in the conversation, not just the odd value.
    Python mode hands the value to `json_dumps`, which degrades just that leaf.
    """
    return model.model_dump(mode="python", **kwargs)


def part_to_dict(part: Any) -> dict[str, Any]:
    """Convert a Part-like object to a serializable dict."""
    if isinstance(part, str):
        return {"text": part}
    if isinstance(part, dict):
        return strip_none_values(part)  # pyright: ignore[reportUnknownArgumentType]
    if hasattr(part, "model_dump"):
        return model_to_json_safe_dict(part, exclude_unset=True, exclude_none=True)
    return strip_none_values(to_dict(part))


def content_union_to_dict(
    content: types.ContentUnion | types.ContentUnionDict,  # pyright: ignore[reportUnknownMemberType, reportUnknownParameterType]
    default_role: str = "user",
) -> dict[str, Any]:
    """Convert a ContentUnion to a Gemini Content dict with 'parts' and 'role'."""
    if isinstance(content, types.Content):
        result = model_to_json_safe_dict(content, exclude_unset=True, exclude_none=True)
        if "role" not in result:
            result["role"] = default_role
        return result
    elif isinstance(content, str):
        return {"role": default_role, "parts": [{"text": content}]}
    elif isinstance(content, dict):
        if "parts" in content:
            result = dict(content)  # pyright: ignore[reportUnknownArgumentType]
            result["parts"] = [part_to_dict(p) for p in cast(list[Any], result["parts"])]
            if "role" not in result:
                result["role"] = default_role
            return result
        else:
            return {"role": default_role, "parts": [part_to_dict(content)]}
    elif isinstance(content, list):
        return {"role": default_role, "parts": [part_to_dict(p) for p in content]}  # pyright: ignore[reportUnknownVariableType]
    else:
        return {"role": default_role, "parts": [part_to_dict(content)]}
