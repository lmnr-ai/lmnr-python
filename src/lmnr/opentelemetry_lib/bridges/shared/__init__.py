"""Helpers shared by the bridges: the GenAI attributes and message shape every
bridge writes, whatever its source SDK.

- `attributes.py`: Laminar attribute names with no OTel semconv constant,
  provider aliases and request parameter mapping.
- `messages.py`: `normalize_messages`, LLM messages in Laminar's shape.
- `ids.py`: deterministic span ids (FNV-1a, same as the TS SDK).
- `spans.py`: `BridgeSpan`, for spans built after the fact with explicit ids.
"""
