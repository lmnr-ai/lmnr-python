"""LangSmith's run conventions, read the same way by Laminar's LangChain
instrumentation and the LangSmith bridge: thread and user metadata keys,
LangChain's internal tags, `ls_provider` names and finish reasons.

A leaf (no lmnr imports): both sides import it, and the bridges package is
imported by `Laminar` itself.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, cast

# Metadata keys LangSmith reads as a thread (a conversation) id, in its order.
# LangChain copies LangGraph's `configurable.thread_id` into the metadata.
SESSION_METADATA_KEYS = ("session_id", "thread_id", "conversation_id")
USER_METADATA_KEY = "user_id"

# A run LangSmith's UI hides, e.g. LangGraph's `__start__` node.
HIDDEN_TAG = "langsmith:hidden"
# Tags LangChain and LangGraph add to mark steps (`seq:step:1`, `graph:step:2`,
# `map:key:...`) and LangSmith's own `langsmith:*` markers.
_INTERNAL_TAG = re.compile(r"^(seq:step:\d+|graph:step:\d+|map:key:.*|langsmith:.*)$")

# LangChain's `ls_provider` values that differ from the provider names in
# Laminar's model prices.
LS_PROVIDER_ALIASES = {
    "amazon_bedrock": "bedrock",
    "google_vertexai": "vertex_ai",
    "google_genai": "gemini",
}

# Provider finish reasons as the GenAI semconv names them.
FINISH_REASONS = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_call",
    "function_call": "tool_call",
    "content_filter": "content_filter",
    # Anthropic
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_call",
    "max_tokens": "length",
}


def metadata_text(value: Any) -> str | None:
    """A metadata value as an id: non-empty strings and numbers."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str) and value:
        return value
    return None


def session_id(metadata: Mapping[str, Any] | None) -> str | None:
    """The run's thread, which becomes the Laminar session."""
    for key in SESSION_METADATA_KEYS:
        if value := metadata_text((metadata or {}).get(key)):
            return value
    return None


def user_id(metadata: Mapping[str, Any] | None) -> str | None:
    return metadata_text((metadata or {}).get(USER_METADATA_KEY))


def user_tags(tags: Any) -> list[str]:
    """The run's own tags: without LangChain's step tags and LangSmith's
    markers, deduplicated."""
    if not isinstance(tags, list):
        return []
    kept = [t for t in cast(list[Any], tags) if isinstance(t, str) and not _INTERNAL_TAG.match(t)]
    return list(dict.fromkeys(kept))


def is_hidden(tags: Any) -> bool:
    return isinstance(tags, list) and HIDDEN_TAG in cast(list[Any], tags)


def provider_name(metadata: Mapping[str, Any] | None) -> str | None:
    """`ls_provider` as Laminar's model prices name the provider."""
    provider = (metadata or {}).get("ls_provider")
    if not isinstance(provider, str) or not provider:
        return None
    return LS_PROVIDER_ALIASES.get(provider, provider)


def finish_reason(value: Any) -> str | None:
    return FINISH_REASONS.get(value, value) if isinstance(value, str) and value else None
