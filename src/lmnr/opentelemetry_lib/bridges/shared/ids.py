"""Deterministic OTel ids for spans a bridge builds from a source SDK's
records, so a record's children (and late halves of the same record) find it
without coordination. The TS SDK computes the same values."""

from __future__ import annotations

import uuid

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK_64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64(text: str) -> int:
    """64-bit FNV-1a of `text`'s lowercase UTF-8 bytes, never 0 (an invalid
    OTel id). Same as the TS SDK."""
    value = _FNV_OFFSET
    for byte in text.lower().encode():
        value = ((value ^ byte) * _FNV_PRIME) & _MASK_64
    return value or 1


def ids_path_entry(span_id: int) -> str:
    """A span id as Laminar writes it into `lmnr.span.ids_path` (UUID form)."""
    return str(uuid.UUID(int=span_id))
