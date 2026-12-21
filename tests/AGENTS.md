# tests/

## Overview

- **Tests use VCR.py** to record/replay HTTP responses in `tests/cassettes/`
- **Tests use InMemorySpanExporter** configured in `tests/conftest.py` for span assertions

## Instrumentation tests (VCR)

- Tests under `tests/test_instrumentations/**` replay via VCR cassettes in `cassettes/<module-name>/`. Sensitive headers are filtered by the root `vcr_config` (`authorization`, `api-key`, `x-api-key`, `x-goog-api-key`).
- **A module-level `vcr_config` fixture REPLACES the root one, it does not merge.** `test_anthropic/conftest.py` overrode it with only `x-api-key`. The sandbox's `ANTHROPIC_API_KEY` is an OAuth-style token that the SDK sends as `authorization: Bearer sk-ant-...`, so a recording there wrote the live token into the cassette. That override now filters `authorization` too. When you override `vcr_config`, keep every root filter, and `grep -c 'sk-ant\|Bearer'` a new anthropic cassette before committing it.
- The sandbox sets `ANTHROPIC_BASE_URL` / `ANTHROPIC_BEDROCK_BASE_URL` to a local proxy; when recording new anthropic cassettes, **unset those two env vars** first or the cassette will record `http://127.0.0.1:...` and fail to replay against `api.anthropic.com`. Use `unset ANTHROPIC_BASE_URL ANTHROPIC_BEDROCK_BASE_URL` before running `pytest --record-mode=once`. Replays need `ANTHROPIC_BASE_URL=https://api.anthropic.com` for the same reason.
- The sandbox also sets `AWS_BEARER_TOKEN_BEDROCK`. anthropic >= 1 reads it as the Bedrock `api_key` and raises "Cannot specify both api_key and AWS credentials" when AWS keys are passed too, so Bedrock fixtures `monkeypatch.delenv` it.
- The sandbox's `AZURE_OPENAI_*` env makes `test_openai/traces/test_azure.py` miss its cassettes (6 `CannotOverwriteExistingCassetteException` failures on a clean tree too).
- Re-record a single module with `rm -rf tests/.../cassettes/<module>/ && pytest <path> --record-mode=once`. The `pytest-recording` default `record_mode` is `none`, not `once`: replays work without flags as long as the cassette exists, but a missing cassette fails with `CannotOverwriteExistingCassetteException`, and recording a new one requires `--record-mode=once`.
- **Recording a single new test:** pass `-k <test_name> --record-mode=once`, not the whole module. A failed recording still writes a cassette file (e.g. an HTTP 400 from a setup call), so delete the stub before retrying or the next run replays the error.
- **Real API keys for recording:** tests that need a live key read it from the environment (e.g. `Client(api_key=os.getenv("GEMINI_API_KEY", "123"))`), so replay works with the `"123"` placeholder. Keys are never written to cassettes: `x-goog-api-key` is a filtered header and Gemini's `key` query parameter is filtered by `filter_query_parameters`. Check a new cassette with `grep -c AIza` before committing.
- **Provider minimums apply to recorded content:** Gemini rejects cached content under 2048 tokens (`Cached content is too small`), so cache fixtures need a large corpus, not a short string.

## httpx2 and mock transports

- vcrpy >= 9 intercepts `httpx2` (openai 3.x, anthropic >= 2, typesafe-sdk), so happy-path live calls use cassettes, not `MockTransport`. Keep `MockTransport` only where a cassette cannot express the case (API errors, debug-replay cache hits that must make no request) or there is no key to record with (typesafe, groq, cohere).
- A cassette holds the *recorded* request, so on replay `cassette.requests[0].headers` is stale (e.g. an old `traceparent`). To assert on the live request, spy on `send` and select by path (see the `sent` fixture in `test_langchain.py`).
- langchain-openai shares its default async client across tests; give each `ChatOpenAI` its own `http_client` / `http_async_client` or later async tests fail with "Event loop is closed".

## Spy tests on global httpx

- **A leaked claude_agent `proxy-monitor-*` health-check thread (see `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/claude_agent/AGENTS.md`) is what made `test_openai/traces/test_chat.py::test_chat_context_propagation` flake in `scheduled-tests.yml`** (~1 run in 8; it passes on re-run, which is why it read as a transient). The context-propagation tests patch `httpx.Client.send` GLOBALLY (`httpx2.Client.send` since openai 3.x, which moved to `httpx2`; the proxy health check still uses `httpx`), so the stray health GET landed inside their spy and blew `assert_called_once` ("Called 2 times"), then hit VCR under `record_mode=none` and surfaced as a confusing `CannotOverwriteExistingCassetteException` for a request no test made. Failure depends only on whether a 1s tick falls inside a few-millisecond window, so a small local sample will NOT reproduce it — reproduce by asserting no `proxy-monitor-*` thread survives the claude_agent module instead. The 6 spy tests (chat / completions / embeddings, sync + async) now select their request via `single_request_to_path(spy.mock, "/v1/...")` rather than asserting on all global httpx traffic; **keep that pattern for any new spy test** — a global `assert_called_once` is a latent flake, and `call_args` (the LAST call) can silently be someone else's request.

## Parametrized scenarios

- `test_concurrency.py` runs every asyncio / threading / thread-pool scenario once per span API through its `span_api` fixture (`@observe()` vs `Laminar.start_as_current_span` + `set_span_output`); write a new concurrency scenario once, against `span_api.traced` / `span_api.atraced`. Its `default_cassette_name` (the test's `originalname`) lets both variants replay one cassette.
- `test_google_adk.py`: only tests whose behavior depends on ADK's telemetry schema request the `adk_schema` fixture (legacy + v2); legacy-only ones narrow it with `LEGACY_ONLY` (`indirect` parametrization) instead of skipping under v2. Everything else runs once under the default (v2) schema, set by the autouse `default_adk_schema`.
- `tests/test_bridges/conftest.py` holds the `init_tracing` fixture (patches `lmnr.sdk.laminar.init_tracing`, resets the initialized flag, uninstalls bridges on teardown) and `init_kwargs()` (the kwargs `Laminar.initialize` passed to it) shared by every bridge's `test_initialize.py`; a bridge's own extra cleanup goes in a small fixture in its own file (langfuse's `_no_langfuse_clients`).

## Real sockets in tests

- **Never `bind()` a hard-coded port in a test; bind port 0 and read `getsockname()[1]`.** Fixed ports like 45300 fall inside the kernel's ephemeral range (32768–60999 on CI's Ubuntu), so any outgoing connection that recently picked that port as its *source* port leaves it in TIME_WAIT for ~60s, and `bind` then fails with `[Errno 98] Address already in use` **even with `SO_REUSEADDR`**: Linux only ignores a TIME_WAIT conflict when the old socket also set `SO_REUSEADDR`, and client sockets don't. This is what made `test_claude_agent/test_proxy_unit.py::test_is_port_open` flake on PR checks (LAM-2421). Reproduce it deterministically by connecting a client socket explicitly bound to the port, closing it client-first, then binding. For a guaranteed-closed port (connect gets refused), use `refused_port()` from `tests/_net.py`: on Linux it keeps a socket bound to port 0 *without* calling `listen()`, which reserves the port (nothing else can take it, a connect can't loop back to itself) and makes connects fail at once. **macOS/BSD silently drops SYNs to such a socket**, so a connect times out instead of being refused (a 2 s `ConnectTimeout` where the test expected `ConnectError`); there `refused_port()` releases the port right away.
- **HTTP servers in tests:** `tests/_net.py` `start_http_server` / `stop_http_server` / `serve_http`. They poll every 10 ms (`serve_forever`'s default 0.5 s made each `shutdown()` cost half a second, ~30 s across the suite) and call `server_close()`. A server built elsewhere (`lmnr.evals.mocks.server.http_server`) gets `serve_forever(0.01)` and `shutdown()` + `server_close()` in a `finally`.

## Portability (macOS vs CI's Ubuntu)

- The suite must pass on macOS too. Linux-only behavior the relay relies on in containers (`/proc/<pid>/cmdline|comm|status`, `prctl` process names, zombie detection) goes in tests marked `LINUX_ONLY` (`tests/_net.py`) or behind `IS_LINUX`, with the portable part in a test of its own. Don't shell out to GNU-only tools (`timeout`); emulate them in Python. On macOS a pipe's `fstat().st_nlink` is 0, so feed "file still linked" cases from a real file.
- An env var that's *set but empty* (some shells export `ANTHROPIC_API_KEY=`) must count as unset in fixtures: `if not os.environ.get(name): monkeypatch.setenv(name, ...)`. Never write `os.environ[...]` directly in a test or fixture: it leaks into every later test and subprocess.

## Global state

- `Laminar` class state (`_Laminar__*`: initialized flag, key, URLs, global metadata, debug exit hook) outlives a test. Any test that calls `Laminar.initialize` or sets that state uses the `laminar_state` fixture (`tests/conftest.py`), which restores all of it. A leaked `__global_metadata` stamped `{"foo": "bar"}` onto every later span (`test_global_metadata.py` → `test_tracing.py::test_metadata_does_not_leak`).
- Provider `instrumentor` fixtures must not `uninstrument()` an instrumentor the session's `Laminar.initialize` already instrumented: guard with `was_already_instrumented` (`test_openai/conftest.py`).
- Tests that load an `eval.py` (`describe`, `load_module`) use `isolated_eval_imports` (`pytestmark` in `test_evals*.py`): it restores `sys.path`, drops modules under `tmp_path` and resets `lmnr.evals.runner._modules`. Match module files by string prefix; `Path.resolve()` over all of `sys.modules` costs ~0.3 s per test.
- `_init_debug_runtime` registers an atexit hook that prints `LMNR_DEBUG_RUN {...}` after pytest's capture ends and writes `.lmnr/debug-session.json` in the cwd (the next run reads it back). `test_debug_runtime.py`'s autouse `isolated_debug_runtime` chdirs to `tmp_path` and stubs `atexit`.
- litellm copies `litellm.callbacks` into its success/failure lists, so `litellm.callbacks = []` doesn't remove a callback; `test_litellm.py`'s autouse fixture calls `litellm.logging_callback_manager._reset_all_callbacks()`.
- The session fixture's `Laminar.initialize` uses an HTTP log exporter to a closed local port on purpose. With the default gRPC one, the channel's poller made every later `fork()` (the relay / `sh` tests run commands in-process) print `FD from fork parent still in poll list` to the child's stderr, which failed stream assertions depending on timing and test order. Check new tests in reversed order too: `pytest $(find tests -name 'test_*.py' -not -path '*/fixtures/*' -not -name test_mcp_v1.py | sort -r)`.
- No live network: API errors use a `MockTransport` (`unauthorized_openai_client` in `test_openai/conftest.py`), not a real call with a bad key, and nothing is downloaded at import.

## Debug tests

- Debug tests (`tests/test_debug_*.py`) are isolated unit tests that do NOT need VCR cassettes — they use `monkeypatch` for env vars and `_FakeSpan`/`_FakeRuntime`/`_RecordingCache`/`_SpyDebugClient` doubles. `replay.py` no longer imports `laminar` (the latch moved into `sdk/debug/__init__.py`).

## Known flakes

- **Every langchain-instrumentation test fails on a clean `main` checkout in the agent sandbox** — the four `test_instrumentations/test_langchain.py::test_langchain_langgraph*` cases plus `test_concurrency.py`'s and `test_tracing.py`'s `*_langchain` cases. They fail as `assert 0 == N`: the instrumentation emits no spans at all. Deterministic (not a flake), environment-only, and unrelated to whatever you are changing; confirm with `git stash` before chasing one.
- **`test_litellm.py::test_litellm_completion_activates_span_for_otel_callbacks` is flaky at roughly 3-in-6, independent of any batching change** (verified by running the full suite six times on a clean tree and six times with the batch-processor work applied — identical rates). It fails with `KeyError: 'span_id'`, i.e. litellm's success callback never fired. Do not chase it as a regression from an export/batching change; a small sample will mislead you into thinking your branch caused it.
