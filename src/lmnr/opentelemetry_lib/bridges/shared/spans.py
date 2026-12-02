"""Spans a bridge builds itself, after the fact and with explicit ids."""

from __future__ import annotations

from opentelemetry.sdk.trace import Span as SDKSpan


class BridgeSpan(SDKSpan):
    """A span built from a finished source-SDK record. The SDK only lets
    subclasses of `Span` be constructed directly; tracers can't take explicit
    ids."""
