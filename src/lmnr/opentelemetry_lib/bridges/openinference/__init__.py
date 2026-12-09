"""openinference -> Laminar bridge (Arize AX, Arize Phoenix, any openinference
instrumentation).

openinference instrumentors record OpenTelemetry spans with openinference's
attributes on whatever tracer provider they are given: `arize.otel.register`'s,
`phoenix.otel.register`'s, or one the app built. The bridge adds a span
processor to that provider (found through `OITracer`, `attachment.py`), which
hands Laminar a copy of every span it ends, translated to Laminar's attributes
(`translate.py`). The provider's own exporters are untouched.
"""

from __future__ import annotations

from packaging.version import InvalidVersion, parse
from typing_extensions import override

from lmnr.opentelemetry_lib.bridges.base import Bridge, BridgeContext, LaminarBridge
from lmnr.opentelemetry_lib.bridges.openinference.attachment import OITracerAttachment
from lmnr.opentelemetry_lib.bridges.openinference.processor import (
    OpenInferenceBridgeSpanProcessor,
)
from lmnr.opentelemetry_lib.tracing.instruments import Instruments
from lmnr.opentelemetry_lib.utils.package_check import get_package_version, is_package_installed
from lmnr.sdk.log import get_default_logger

logger = get_default_logger(__name__)

PACKAGE = "openinference-instrumentation"
# The first release with `OITracer`, which every instrumentor uses since.
MIN_VERSION = "0.1.12"


def _version() -> str | None:
    if not is_package_installed(PACKAGE):
        return None
    return get_package_version(PACKAGE)


class OpenInferenceBridge(LaminarBridge):
    bridge: Bridge = Bridge.OPENINFERENCE
    requirement: str = f"{PACKAGE} >= {MIN_VERSION} (`pip install -U {PACKAGE}`)"
    # openinference instruments every LLM provider and agent framework these
    # cover. Browser / sandbox instrumentations and the Claude Agent SDK stay
    # on. Same set as the Langfuse bridge's.
    conflicting_instruments: frozenset[Instruments] = frozenset(
        {
            Instruments.ANTHROPIC,
            Instruments.COHERE,
            Instruments.DEEPAGENTS,
            Instruments.GOOGLE_ADK,
            Instruments.GOOGLE_AIPLATFORM,
            Instruments.GOOGLE_GENAI,
            Instruments.GROQ,
            Instruments.LANGCHAIN,
            Instruments.LANGGRAPH,
            Instruments.LITELLM,
            Instruments.MCP,
            Instruments.MICROSOFT_AGENT_FRAMEWORK,
            Instruments.OPENAI,
            Instruments.OPENAI_AGENTS,
            Instruments.OPENROUTER,
            Instruments.PYDANTIC_AI,
        }
    )
    # `arize.otel.register` / `phoenix.otel.register` set their provider
    # globally, and openinference instrumentors default to the global one.
    # Were Laminar's global, Arize's `set_tracer_provider` would be refused
    # and the instrumentors would write untranslated spans straight to
    # Laminar, and none to Arize.
    requires_private_tracer_provider: bool = True
    inherits_global_context: bool = True

    def __init__(self) -> None:
        self._attachment: OITracerAttachment | None = None

    @override
    def is_available(self) -> bool:
        version = _version()
        if version is None:
            return False
        try:
            return parse(version) >= parse(MIN_VERSION)
        except InvalidVersion:
            return False

    @override
    def install(self, context: BridgeContext) -> bool:
        self.uninstall()
        if not self.is_available():
            logger.warning(
                "The openinference bridge needs %s; openinference spans will not be sent "
                + "to Laminar.",
                self.requirement,
            )
            return False
        processor = OpenInferenceBridgeSpanProcessor(context.span_processor, _version())
        attachment = OITracerAttachment(processor, context.tracer_provider)
        self._attachment = attachment
        try:
            if attachment.patch():
                return True
        except Exception:
            logger.warning("Failed to install the openinference bridge", exc_info=True)
        self.uninstall()
        return False

    @override
    def uninstall(self) -> None:
        attachment = self._attachment
        self._attachment = None
        if attachment is None:
            return
        try:
            attachment.unpatch()
            attachment.detach_all()
        except Exception:
            logger.debug("Failed to uninstall the openinference bridge", exc_info=True)


__all__ = ["OpenInferenceBridge"]
