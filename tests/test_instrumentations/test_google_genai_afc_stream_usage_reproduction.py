import asyncio

from google.genai import types

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.google_genai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)


class _FakeSpan:
    def __init__(self):
        self.attributes = {}
        self.ended = False

    def add_event(self, *args, **kwargs):
        pass

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def is_recording(self):
        return not self.ended

    def end(self):
        self.ended = True


def _text_chunk(prompt, out, total, text):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt,
            candidates_token_count=out,
            total_token_count=total,
        ),
        model_version="gemini-test",
    )


def _call_chunk(prompt, out, total):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(name="get_weather", args={"city": "Oslo"})
                        )
                    ],
                )
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt,
            candidates_token_count=out,
            total_token_count=total,
        ),
        model_version="gemini-test",
    )


def _afc_chunks():
    # Turn 1 (billed generation): prompt 40, cumulative output 6 -> 11
    # Turn 2 (billed generation): prompt 90, cumulative output 3 -> 9
    return [
        _text_chunk(40, 6, 46, "Let me check. "),
        _call_chunk(40, 11, 51),
        _text_chunk(90, 3, 93, "It is "),
        _text_chunk(90, 9, 99, "sunny."),
    ]


def test_sync_afc_stream_output_tokens_summed_across_generations():
    span = _FakeSpan()
    chunks = _afc_chunks()
    yielded = list(_build_from_streaming_response(span, iter(chunks)))

    assert len(yielded) == len(chunks)
    # both generations are billed: 11 + 9
    assert span.attributes.get("gen_ai.usage.output_tokens") == 20


def test_async_afc_stream_output_tokens_summed_across_generations():
    span = _FakeSpan()
    chunks = _afc_chunks()

    async def _source():
        for c in chunks:
            yield c

    async def _run():
        out = []
        async for c in _abuild_from_streaming_response(span, _source()):
            out.append(c)
        return out

    yielded = asyncio.run(_run())

    assert len(yielded) == len(chunks)
    assert span.attributes.get("gen_ai.usage.output_tokens") == 20
