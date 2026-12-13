from google.genai import types

from lmnr.opentelemetry_lib.opentelemetry.instrumentation.google_genai import (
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


def _chunk(part, prompt, output, total):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt,
            candidates_token_count=output,
            total_token_count=total,
        ),
        model_version="gemini-test",
    )


def test_afc_stream_sums_output_tokens_of_every_generation():
    # Automatic function calling: one generate_content_stream call yields the chunks
    # of two billed generations. Usage is cumulative within a generation and
    # restarts for the second one (new prompt that includes the tool result).
    call = types.Part(function_call=types.FunctionCall(name="get_weather", args={"location": "x"}))
    chunks = [
        # generation 1: prompt 10, output 5 -> 8
        _chunk(types.Part(text="Let me check. "), 10, 5, 15),
        _chunk(call, 10, 8, 18),
        # generation 2: prompt 30, output 4 -> 12
        _chunk(types.Part(text="It is "), 30, 4, 34),
        _chunk(types.Part(text="sunny."), 30, 12, 42),
    ]

    span = _FakeSpan()
    consumed = list(_build_from_streaming_response(span, iter(chunks)))
    assert len(consumed) == len(chunks)

    # both generations' parts end up in the output messages...
    assert "get_weather" in span.attributes["gen_ai.output.messages"]
    # ...so both generations' billed output tokens must be counted: 8 + 12
    assert span.attributes["gen_ai.usage.output_tokens"] == 20
