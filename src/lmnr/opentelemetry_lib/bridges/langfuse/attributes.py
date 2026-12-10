"""Attribute-name constants for the Langfuse -> Laminar bridge. Pure data."""

from __future__ import annotations

LANGFUSE_TRACER_NAME = "langfuse-sdk"

# Langfuse attribute names (mirrors langfuse._client.attributes.LangfuseOtelSpanAttributes)
# Duplicated here so this module has no hard import dependency on langfuse.
LF_TRACE_INPUT = "langfuse.trace.input"
LF_TRACE_OUTPUT = "langfuse.trace.output"
LF_TRACE_TAGS = "langfuse.trace.tags"
LF_TRACE_METADATA_PREFIX = "langfuse.trace.metadata"
LF_TRACE_USER_ID = "user.id"
LF_TRACE_SESSION_ID = "session.id"
# Older names Langfuse's server still reads (before `user.id` / `session.id`).
LF_TRACE_COMPAT_USER_ID = "langfuse.user.id"
LF_TRACE_COMPAT_SESSION_ID = "langfuse.session.id"
# Set on a span Langfuse must treat as the trace root despite its parent.
LF_AS_ROOT = "langfuse.internal.as_root"

# Metadata keys Langfuse's server reads as trace session / user / tags, from
# observation or trace metadata. The `langfuse.openai` integration documents
# them (`metadata={"langfuse_session_id": ...}`) and records them as plain
# observation metadata.
LF_METADATA_SESSION_ID = "langfuse_session_id"
LF_METADATA_USER_ID = "langfuse_user_id"
LF_METADATA_TAGS = "langfuse_tags"
LF_METADATA_TRACE_KEYS = {LF_METADATA_SESSION_ID, LF_METADATA_USER_ID, LF_METADATA_TAGS}

LF_OBSERVATION_TYPE = "langfuse.observation.type"
LF_OBSERVATION_INPUT = "langfuse.observation.input"
LF_OBSERVATION_OUTPUT = "langfuse.observation.output"
LF_OBSERVATION_MODEL = "langfuse.observation.model.name"
LF_OBSERVATION_MODEL_PARAMETERS = "langfuse.observation.model.parameters"
LF_OBSERVATION_METADATA_PREFIX = "langfuse.observation.metadata"
LF_OBSERVATION_USAGE_DETAILS = "langfuse.observation.usage_details"
LF_OBSERVATION_COST_DETAILS = "langfuse.observation.cost_details"
LF_OBSERVATION_LEVEL = "langfuse.observation.level"
LF_OBSERVATION_STATUS_MESSAGE = "langfuse.observation.status_message"

# Langfuse "observation types" that represent LLM calls. See
# langfuse._client.constants.ObservationTypeGenerationLike. Any of these maps
# to Laminar's LLM span type.
LF_LLM_OBSERVATION_TYPES = {"generation", "completion", "embedding"}
LF_TOOL_OBSERVATION_TYPES = {"tool"}
