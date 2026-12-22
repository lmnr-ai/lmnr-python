`python_payloads.json`: the span attributes openinference really recorded, per scenario, on an
`openinference.instrumentation.TracerProvider` with an in-memory exporter (openinference-instrumentation
0.1.84, -openai 0.1.78, -anthropic 3.4.0, openai `gpt-5.4-nano`, anthropic `claude-haiku-4-5`):

- `openai_chat`: a two-call tool loop (`get_weather`) on Chat Completions, inside `using_session` /
  `using_user` / `using_metadata` / `using_tags`.
- `openai_chat_stream`: one streamed chat call with `include_usage`.
- `openai_responses`: the same tool loop on the Responses API, with `instructions`.
- `anthropic`: the same tool loop on Messages, with a `system` prompt.
- `manual`: `tracer.chain` / `tracer.tool` decorators, an AGENT span with `set_input` / `set_output`,
  a span with no kind, and a CHAIN span that raised.

Re-record by running those calls against the instrumentors and dumping `name`, `status.status_code.name`
and `attributes` of each finished span.
