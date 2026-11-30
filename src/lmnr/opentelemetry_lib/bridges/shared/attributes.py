"""GenAI attributes the bridges write: names with no OTel semconv constant,
LangChain provider aliases and the request parameter mapping."""

from __future__ import annotations

from typing import Any, cast

from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_REQUEST_CHOICE_COUNT,
    GEN_AI_REQUEST_FREQUENCY_PENALTY,
    GEN_AI_REQUEST_MAX_TOKENS,
    GEN_AI_REQUEST_PRESENCE_PENALTY,
    GEN_AI_REQUEST_SEED,
    GEN_AI_REQUEST_STOP_SEQUENCES,
    GEN_AI_REQUEST_TEMPERATURE,
    GEN_AI_REQUEST_TOP_K,
    GEN_AI_REQUEST_TOP_P,
)
from opentelemetry.util.types import AttributeValue

# Laminar keys with no OTel semconv constant. The others the bridge writes
# (`gen_ai.input.messages`, `gen_ai.usage.input_tokens`, ...) come from
# `opentelemetry.semconv._incubating.attributes.gen_ai_attributes`.
GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS = "gen_ai.usage.cache_write.input_tokens"
LLM_USAGE_TOTAL_TOKENS = "llm.usage.total_tokens"
GEN_AI_USAGE_INPUT_COST = "gen_ai.usage.input_cost"
GEN_AI_USAGE_OUTPUT_COST = "gen_ai.usage.output_cost"
GEN_AI_USAGE_COST = "gen_ai.usage.cost"
GEN_AI_REQUEST_REASONING_LEVEL = "gen_ai.request.reasoning.level"
GEN_AI_REQUEST_REASONING_SUMMARY = "gen_ai.request.reasoning_summary"
GEN_AI_REQUEST_SERVICE_TIER = "gen_ai.request.service_tier"

# LangChain's `ls_provider` values that differ from the provider names in
# Laminar's model prices.
LS_PROVIDER_ALIASES = {
    "amazon_bedrock": "bedrock",
    "google_vertexai": "vertex_ai",
    "google_genai": "gemini",
}

# Model parameter keys (Langfuse `model_parameters`, openinference
# `llm.invocation_parameters`) -> the request attributes Laminar's own
# instrumentations write. The first key present wins (the max-token aliases);
# the rest stay in the raw attribute.
_NUMBER_MODEL_PARAMETERS = (
    ("temperature", GEN_AI_REQUEST_TEMPERATURE),
    ("top_p", GEN_AI_REQUEST_TOP_P),
    ("top_k", GEN_AI_REQUEST_TOP_K),
    ("max_tokens", GEN_AI_REQUEST_MAX_TOKENS),
    ("max_completion_tokens", GEN_AI_REQUEST_MAX_TOKENS),
    ("max_output_tokens", GEN_AI_REQUEST_MAX_TOKENS),
    ("frequency_penalty", GEN_AI_REQUEST_FREQUENCY_PENALTY),
    ("presence_penalty", GEN_AI_REQUEST_PRESENCE_PENALTY),
    ("seed", GEN_AI_REQUEST_SEED),
    ("n", GEN_AI_REQUEST_CHOICE_COUNT),
)
_STRING_MODEL_PARAMETERS = (
    ("reasoning_effort", GEN_AI_REQUEST_REASONING_LEVEL),
    ("reasoning_summary", GEN_AI_REQUEST_REASONING_SUMMARY),
    ("service_tier", GEN_AI_REQUEST_SERVICE_TIER),
)


def model_parameter_attributes(
    params: Any,
) -> tuple[dict[str, AttributeValue], dict[str, Any] | None]:
    """Request attributes from a parsed model parameters object, and the
    parameters left unmapped (None when `params` isn't an object)."""
    out: dict[str, AttributeValue] = {}
    if not isinstance(params, dict):
        return out, None
    rest = dict(cast(dict[str, Any], params))
    for key, attr in _NUMBER_MODEL_PARAMETERS:
        value = rest.get(key)
        # Python LangChain records an unset `max_tokens` as "Infinity".
        if isinstance(value, (int, float)) and not isinstance(value, bool) and attr not in out:
            out[attr] = value
            del rest[key]
    for key, attr in _STRING_MODEL_PARAMETERS:
        value = rest.get(key)
        if isinstance(value, str) and value:
            out[attr] = value
            del rest[key]
    stop = rest.get("stop")
    stops = [stop] if isinstance(stop, str) else stop
    if (
        isinstance(stops, list)
        and stops
        and all(isinstance(s, str) for s in cast(list[Any], stops))
    ):
        out[GEN_AI_REQUEST_STOP_SEQUENCES] = cast(list[str], stops)
        del rest["stop"]
    return out, rest
