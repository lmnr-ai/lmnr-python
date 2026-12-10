import json
from types import SimpleNamespace as NS
from typing import Any, cast

import pytest
from anthropic.types import RawContentBlockStartEvent

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.anthropic.streaming import (
    build_from_streaming_response,
)


@pytest.mark.parametrize(
    "block",
    [
        {"type": "redacted_thinking", "data": "opaque"},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com",
                    "title": "Example",
                    "encrypted_content": "abc",
                }
            ],
        },
    ],
)
def test_stream_whole_blocks_are_recorded(block: dict[str, Any]):
    attributes: dict[str, Any] = {}
    span = NS(
        is_recording=lambda: True,
        set_attribute=attributes.__setitem__,
        set_status=lambda *_: None,
        end=lambda: None,
    )
    start = RawContentBlockStartEvent.model_validate(
        {"type": "content_block_start", "index": 0, "content_block": block}
    )

    stream = build_from_streaming_response(cast(Any, span), iter([start]), None, {})
    list(cast(Any, stream))

    output = json.loads(attributes["gen_ai.output.messages"])
    assert output[0]["content"] == [block]
