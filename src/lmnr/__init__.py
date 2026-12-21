from __future__ import annotations

from typing import TYPE_CHECKING

from .opentelemetry_lib.bridges import Bridge
from .opentelemetry_lib.tracing.attributes import Attributes
from .opentelemetry_lib.tracing.default_initializers import (
    register_default_initializers,
)
from .opentelemetry_lib.tracing.instruments import Instruments
from .opentelemetry_lib.tracing.processor import LaminarSpanProcessor
from .opentelemetry_lib.tracing.span import LaminarSpan
from .opentelemetry_lib.tracing.tracer import get_laminar_tracer_provider, get_tracer
from .sdk.client.asynchronous.async_client import AsyncLaminarClient
from .sdk.client.synchronous.sync_client import LaminarClient
from .sdk.datasets import EvaluationDataset, LaminarDataset
from .sdk.decorators import observe
from .sdk.evaluations import evaluate
from .sdk.laminar import Laminar
from .sdk.mock import MockedError
from .sdk.types import (
    InstrumentOptions,
    LaminarSpanContext,
    MaskInputOptions,
    SessionRecordingOptions,
)

if TYPE_CHECKING:
    from .opentelemetry_lib.litellm import LaminarLiteLLMCallback

# Registered here, outside the instruments <-> instrumentors <-> Laminar import
# loop; see `tracing/default_initializers.py`.
register_default_initializers()

__all__ = [
    "AsyncLaminarClient",
    "Attributes",
    "Bridge",
    "EvaluationDataset",
    "InstrumentOptions",
    "Instruments",
    "Laminar",
    "LaminarClient",
    "LaminarDataset",
    "LaminarLiteLLMCallback",
    "LaminarSpan",
    "LaminarSpanContext",
    "LaminarSpanProcessor",
    "MaskInputOptions",
    "MockedError",
    "SessionRecordingOptions",
    "evaluate",
    "get_laminar_tracer_provider",
    "get_tracer",
    "observe",
]


def __getattr__(name: str):
    # `LaminarLiteLLMCallback` is a deprecated no-op that subclasses litellm's
    # `CustomLogger` when litellm is installed, so importing it eagerly made
    # `import lmnr` import all of litellm (~1.5 s). Load it on first access only.
    if name == "LaminarLiteLLMCallback":
        from .opentelemetry_lib.litellm import LaminarLiteLLMCallback

        return LaminarLiteLLMCallback
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
