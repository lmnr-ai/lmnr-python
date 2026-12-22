# AGENTS.md

Guidance for coding agents working in this repository. Module-specific knowledge lives in nested `AGENTS.md` files next to the code (each has a `CLAUDE.md` symlink so Claude Code loads it on demand); read the relevant one before editing a module.

## Project Overview

Laminar Python SDK - tracing and evaluation framework for AI agents (Laminar is an observability platform for AI agents). Provides automatic instrumentation for LLM providers (OpenAI, Anthropic, Groq, etc.), manual tracing via decorators, and an evaluation framework for testing LLM outputs.

## Commands

```bash
# Install dependencies with all extras
uv sync --all-extras --dev

# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/test_initialize.py

# Run specific test
uv run pytest tests/test_initialize.py::test_laminar_initialize_url_parsing -v

# Lint / format / typecheck (what CI runs)
uv run ruff check
uv run ruff format          # CI: uv run ruff format --check
uv run basedpyright

# CLI commands
lmnr eval <file.py>           # Run evaluations
lmnr datasets pull <id>       # Pull dataset
```

- CI: `lint.yml` (ruff check + format check), `typecheck.yml` (basedpyright), `run-tests.yml` (pytest, plus the Harbor adapter tests in their own env: `integrations/harbor/AGENTS.md`).
- `run-tests.yml` has `uv run --with <pkg>==X ...` overlay steps. `mcp==1.30.0` is permanent while mcp 1.x is supported: the dev pin is mcp 2.x and the 1.x instrumentation is a separate set of wrappers (`instrumentation/mcp/AGENTS.md`). The two `langfuse` overlays (4.x, 3.x) are permanent too: the Langfuse bridge supports three majors and the dev pin can only hold one (`bridges/langfuse/AGENTS.md`). Do not add more overlays without a reason of the same kind.
- The husky pre-commit hook (`.husky/pre-commit`) runs `ruff check --fix` + `ruff format` on staged Python files and fails the commit if ruff changed anything; re-stage and commit again.

## Tooling

- Python `>=3.11` (`requires-python`).
- ruff is the linter and formatter: 100-column lines, `target-version = "py311"`, `BLE001` ignored on purpose (instrumentation catches bare `Exception` so it never crashes the host app). There is no flake8 config; don't lint with it.
- basedpyright reads `pyrightconfig.json`: `reportAny` / `reportExplicitAny` are off everywhere, and `tests/` also turns off `reportPrivateUsage` / `reportUnusedParameter`.
- `examples/agent-evals` is a standalone project (a pnpm TypeScript billing agent, no root Dockerfile; two `agent/eval.py` datasets: `billing` is the recommended setup (`Image` builder with `pnpm_install`, `Postgres` + `ClickHouse` with `case_fixture` seeds, a `Rystic("slack")` mirror, a function mock of the app's observed `incidents.list_recent`, `verify()` with an LLM judge whose `anthropic` is in `evals/pyproject.toml`, which the mock server's layer also gets: `mock_dependencies` defaults to the project's dependencies); `billing-alternatives` shows the other ways (`from_dockerfile`, `mock.http`, seeding in `setup()`, `run_command`, `grade_with_test_sh` in a separate verifier with a Postgres snapshot and a declared artifact)) excluded from the uv workspace, ruff, and basedpyright. The docs' agent evaluations quickstart links to it and quotes some files verbatim, so keep the two in step when you change it (the docs follow once lmnr and lmnr-cli are released). To run it against an unreleased SDK, `LMNR_EVAL_LMNR_SPEC=/repos/lmnr-python npx lmnr-cli eval run` (lmnr-cli `commands/eval/AGENTS.md`); in the agent sandbox unset the shell's `LMNR_PROJECT_API_KEY` / `LMNR_LOG_LEVEL` first, they win over the example's `.env`. Regenerate its `pnpm-lock.yaml` with the `packageManager` pnpm (`npx pnpm@<v> install --lockfile-only`). A local run of `billing` needs a Rystic key (`RYSTIC_TOKEN` in the shell or `.env`; lmnr-cli passes it to local runs of Rystic mirrors); function mocks need an `@lmnr-ai/lmnr` with mock support in the app (0.9.8+, what the example's lockfile pins), so to test an unreleased lmnr-ts, use a copy whose `package.json` points at a `pnpm pack` of it (`file:./lmnr-ai-lmnr.tgz`, plus an `add_file` of it before `pnpm_install`). Its migrations stay at the project root, where an app keeps them: services copy `migrations=` into the image (`src/lmnr/evals/AGENTS.md`, "Service runtime"), so `--remote` trials have them. The plugin sets `LMNR_TRAJECTORY_PATH` for agents even when it can't create the evaluation, so the TS app's `Laminar.initialize()` still runs local-only; lmnr-cli itself refuses a key Laminar rejects (exit 24) before building anything, so a local test needs a real key or one minted on the local stack. The Azure Foundry endpoint in the sandbox (`ANTHROPIC_FOUNDRY_*`, `x-api-key`, base URL `.../anthropic`) serves `claude-sonnet-5`.
- Build backend is `uv_build`; `AGENTS.md` / `CLAUDE.md` are excluded from the sdist and wheel in `[tool.uv.build-backend]`.

## Architecture

### Core SDK (`src/lmnr/sdk/`)
- `laminar.py` - Main `Laminar` class with `initialize()` entry point and span management
- `decorators.py` - `@observe()` decorator for manual instrumentation
- `evaluations/` - `evaluate()` function and `Evaluation` class for running tests
- `client/` - HTTP clients (`LaminarClient`, `AsyncLaminarClient`) for API interactions
- `debug/` - debug mode / replay (cross-language parity surface with the TS SDK)
- `trajectory/` - lmnr-atif, Laminar's extension to Harbor's ATIF trajectory format (spec in `spec/lmnr-atif/`)
- `mock/` - observe-level mocks: `@observe`d calls answered by an eval trial's mock server (`LMNR_MOCK_URL`, protocol in `spec/lmnr-mock/`); TS parity surface

### OpenTelemetry Layer (`src/lmnr/opentelemetry_lib/`)
- `tracing/instruments.py` - `Instruments` enum listing all auto-instrumentable providers
- `tracing/__init__.py` - `init_tracing()` and the module-level tracing singleton (`get_tracer_wrapper` / `is_tracing_initialized` / `flush_tracing` / `shutdown_tracing`); `TracerWrapper` is the plain object holding the OTEL plumbing
- `opentelemetry/instrumentation/` - Provider-specific instrumentors (anthropic/, openai/, groq/, etc.)
- Each provider instrumentor has: `__init__.py` (instrumentor class), `utils.py` (parsing), `span_utils.py` (span creation)

### CLI (`src/lmnr/cli/`)
- `evals.py` - `lmnr eval` command

### Integrations (`src/lmnr/integrations/`)
- `harbor/` - Harbor `JobPlugin`; `harbor/runner.py` - `LaminarAgent` / `LaminarVerifier`, the only module importing Harbor at runtime

### One-file eval runner (`src/lmnr/evals/`)
- `EvalRunner`, `ctx`, the `Image` builder, services (`Postgres`, `ClickHouse`, `Valkey`, `Service.custom`), mirrors (`lmnr.evals.mirrors.Rystic`), mocks (`lmnr.evals.mock`, the in-container mock server, protocol in `spec/lmnr-mock/`), the Laminar image layer (`/opt/lmnr`, `relay.py`), `secret`, `python -m lmnr.evals.describe`; never imports Harbor

## Coding practices

- **Annotations:** start modules with `from __future__ import annotations` and write annotations unquoted, including names imported only under `TYPE_CHECKING`. Quote a type only where Python evaluates it at runtime: `cast("X", ...)`, `TypeVar` bounds, base classes, and `TypeAlias` values. Pydantic models resolve their annotations from module globals, so their field types must be importable at runtime.
- **Zero import cycles.** `basedpyright src/lmnr` reports **zero** import cycles; keep it that way. Pyright counts function-local imports as edges, so "lazy" does not hide a cycle from it.
- **Imports go at the top of the file.** Import inside a function only when:
  - the package may not be installed and the code is only reached when it is (an instrumented or bridged SDK such as `litellm` or `langfuse`; tests that are skipped without it);
  - a type is needed at runtime where `if TYPE_CHECKING:` doesn't cover it;
  - the import is heavy and needed only conditionally (e.g. behind an env var).
  Never for code organisation, and never for always-installed packages (`packaging`, `typing_extensions`, the OTel SDK, test-only dev dependencies inside their own test package).
- **Don't silence `reportPrivateUsage` in `src/`.** It is a warning there, not an error (`tests/` turns it off), and each one marks a place that reaches into another library's internals, which is the first list to check when an upgrade breaks something. Silence real errors only. To use a module-private constant elsewhere, make it public instead.
- **A `shared/` folder holds what is shared inside the module it belongs to**: `instrumentation/shared/` is for helpers used across instrumentations, `bridges/shared/` across bridges. Code one module owns stays in that module, even when a module elsewhere also uses it. If you find yourself importing helpers from a sibling module, it may be a sign to promote those helpers to `shared/` inside their parent.
- Inside `src/lmnr`, import `Laminar` from `lmnr.sdk.laminar`, never `from lmnr import Laminar` (the package `__init__` imports everything).
- **`import lmnr` must not import optional provider SDKs.** `LaminarLiteLLMCallback` (a deprecated no-op subclassing litellm's `CustomLogger`) is exported lazily through a module `__getattr__` in `lmnr/__init__.py`, with a `TYPE_CHECKING` import for types; importing it eagerly made every `import lmnr` import litellm (~1.5 s). `tests/test_initialize.py::test_import_lmnr_does_not_import_litellm` guards it; check a new top-level export with `python -X importtime -c 'import lmnr'`.
- Initializer registry injection and the `tracing/wrapper.py` leaf: `src/lmnr/opentelemetry_lib/tracing/AGENTS.md`.
- **Logging:** always get loggers via `get_default_logger` (`sdk/log.py`); never hand-roll `logging.getLogger(...) + addHandler`, and keep `propagate=False`. Details: `src/lmnr/sdk/AGENTS.md`.
- **HTTP errors:** never assume an error body is JSON; render non-2xx bodies with `describe_response` (`sdk/utils.py`). Keep sync/async client resources in lockstep. Details: `src/lmnr/sdk/AGENTS.md`.
- **Span attributes:** serialize through `json_dumps` (`sdk/utils.py`). It owns bytes encoding (standard base64) and never raises (returns `"{}"`). Details: `src/lmnr/sdk/AGENTS.md`.
- **GenAI messages:** instrumentors stamp `gen_ai.input.messages` / `gen_ai.output.messages`; app-server prefers them over legacy `gen_ai.prompt.{N}.*`. Details: `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/AGENTS.md`.

## Tests

- pytest with VCR.py cassettes for HTTP and an `InMemorySpanExporter` configured in `tests/conftest.py` for span assertions. Cassette recording, sandbox env pitfalls, spy-test patterns, and known flakes: `tests/AGENTS.md`.

## Dev dependencies

- All entries in the `[dependency-groups].dev` section of `pyproject.toml` MUST be pinned to a specific version with `==X.Y.Z`. Do NOT use unbounded specifiers (`>=`, `^`, `~`, `<`, ranges, or bare package names). Pinning keeps the test matrix deterministic across developers and CI. When adding a new dev dep, look up the current release on https://pypi.org and pin to that exact version; bumps then go through a normal PR.

## Releases

- `python-publish.yml` runs on `release: published`. It builds in a job without `id-token`, then publishes from a separate `pypi`-environment job with Trusted Publishing and PEP 740 attestations, then re-verifies the attestations PyPI serves (`pypi-attestations verify pypi --repository ...`, retried because PyPI's integrity API lags).
- The build checks out `github.repository` at `github.sha` with `persist-credentials: false` and fails unless the release tag points to that commit, the commit is on `main`, and the tag (minus a `.postN` / `-post.N` suffix) equals `pyproject.toml`'s version. So: bump the version on `main` first, then tag that commit.
- Keep the verification steps inline in the workflow. A local composite action would be loaded from the checked-out tree, which is the code being verified.
- Actions in this workflow are pinned to commit SHAs with a `# vX.Y.Z` comment. Bump them by resolving the new tag's SHA (`gh api repos/<owner>/<repo>/commits/<tag> --jq .sha`), not by switching back to a floating tag.
- Exception: an action that publishes GitHub immutable releases may be pinned to its exact version tag (`astral-sh/setup-uv@v10.3.0`), since that tag cannot be moved. Check with `gh api repos/<owner>/<repo>/releases/tags/<tag> --jq .immutable` before doing this; floating major tags like `@v10` are never immutable.

## Environment Variables

```
LMNR_PROJECT_API_KEY  # API key (can also pass to initialize())
LMNR_BASE_URL         # API base URL (default: https://api.lmnr.ai)
LMNR_RELEASE          # Release (git SHA) stamped on spans; auto-detected if unset
LMNR_TRAJECTORY_PATH  # Write the run as an lmnr-atif (ATIF) file; local-only, no key needed. May contain {trace_id}, {pid}
LMNR_TRAJECTORY_FORCE_EXPORT  # With LMNR_TRAJECTORY_PATH: also export spans to Laminar
LMNR_MOCK_URL         # Set by eval trials with mocks: observed calls with a mocked key are answered by the mock server
LMNR_MOCK_TIMEOUT_MS  # Per-call timeout for those (default 30000)
LMNR_{INSTRUMENT}_{OPTION}  # Per-instrumentation options, e.g. LMNR_LANGGRAPH_RECORD_GRAPH=false; see tracing/AGENTS.md
```

## Nested AGENTS.md files

- `tests/AGENTS.md` - VCR cassettes, spy-test pattern, debug tests, known flakes
- `src/lmnr/sdk/AGENTS.md` - logging, HTTP error reporting, `json_dumps` / bytes, eval trace type
- `src/lmnr/sdk/debug/AGENTS.md` - debug mode / replay, TS parity
- `src/lmnr/sdk/mock/AGENTS.md` - observe-level mocks: key resolution, fail-closed key fetch + backoff, args, best-effort return conversion, sync vs async clients, span attributes, TS parity, trajectory `mocked` flag
- `src/lmnr/sdk/trajectory/AGENTS.md` - lmnr-atif spec location, version bumps, schema/doc/fixture sync, harbor validation
- `src/lmnr/opentelemetry_lib/bridges/AGENTS.md` - `bridges=` option, the `LaminarBridge` contract shared with the TS SDK
- `src/lmnr/opentelemetry_lib/bridges/langsmith/AGENTS.md` - LangSmith bridge: tap after LangSmith's sampling / redaction (`Client._create_run` / `_update_run`), replica dedupe, create/update merge, deterministic ids, LangChain-instrumentation parity (glue runs, small state, metadata), fixture corpus
- `src/lmnr/opentelemetry_lib/bridges/braintrust/AGENTS.md` - Braintrust bridge: tap on the background logger (`log` for the caller's context, `_unwrap_lazy_values` for merged, masked rows; why not the upload / HTTP / overflow path), `BRAINTRUST_OTEL_COMPAT` crash workaround, rows merged by `span_id`, Braintrust ids as Laminar ids, project logs only, fixture corpus
- `src/lmnr/opentelemetry_lib/bridges/openinference/AGENTS.md` - openinference bridge (Arize AX, Phoenix): `OITracer` hook that finds the provider and self-heals Arize's default-processor wipe, copy-on-end, mirrors the whole provider, openinference -> Laminar translation rules, why not `OPENINFERENCE_ENABLE_GENAI_SEMCONV`
- `src/lmnr/opentelemetry_lib/bridges/langfuse/AGENTS.md` - Langfuse bridge: copy-on-end (never mutate Langfuse's spans), private provider, export-filter mirroring, usage/metadata shapes per langfuse major, version overlays in CI
- `src/lmnr/opentelemetry_lib/tracing/AGENTS.md` - import-cycle wiring, tracing singleton + provider reuse, default instrument set, per-instrumentation options (`instrument_options`), span batching / export, release stamp, trajectory file (`LMNR_TRAJECTORY_PATH`), payload size limit
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/AGENTS.md` - instrumentor structure, error status (exception events), GenAI message attributes
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/anthropic/AGENTS.md` - structured output, `with_raw_response`, native OTel spans (dropped unless content mode), stream manager + error spans, anthropic 2.x / `httpx2`
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/claude_agent/AGENTS.md` - settings.json precedence, proxy
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/cohere/AGENTS.md` - defining-class targets, `embed` on `Client` (batching), v1 NDJSON vs v2 SSE streams, `MockTransport` tests
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/deepagents/AGENTS.md`
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/google_adk/AGENTS.md`
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/google_aiplatform/AGENTS.md` - vertexai SDK: defining-class targets, `.text` raises, gRPC so mocks not VCR
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/google_genai/AGENTS.md` - native Gemini shape, bytes serialization
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/groq/AGENTS.md` - native OpenAI-shape messages, cached / reasoning usage, stream accumulation, `MockTransport` tests
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/langchain/AGENTS.md` - callback handler, hand-off of LLM runs to provider instrumentors, LLM-run suppression flag, LangGraph topology, OpenAI traceparent
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/litellm/AGENTS.md`
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/mcp/AGENTS.md` - 1.x vs 2.x wrapper sets (picked by installed major), 2.x native-span replacement (middleware, `send_discover`, dispatcher `otel_span`), `_meta` trace propagation, 1.x CI overlay, what was dropped from OpenLLMetry
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/microsoft_agent_framework/AGENTS.md`
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/openai/AGENTS.md` - chat `with_raw_response` + cached streams, Responses-API streaming + replay, Decisions API
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/openai_agents/AGENTS.md` - span-I/O invariant, `mcp_tools` span parenting, `SpanError` handling, usage gaps on old SDKs, handoff parenting + root path repair, output-block roles, chat-span dedup
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/openrouter/AGENTS.md`
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/pydantic_ai/AGENTS.md`
- `src/lmnr/opentelemetry_lib/opentelemetry/instrumentation/temporal/AGENTS.md`
- `src/lmnr/integrations/harbor/AGENTS.md` - Harbor plugin, `EvalRunner` adapters (`runner.py`), traced `verify()`
- `src/lmnr/evals/AGENTS.md` - `EvalRunner` (`agent/eval.py` datasets): ctx, env / secrets precedence, describe JSON, no Harbor imports; the `Image` builder (compile order, build context, composition, determinism, golden tests), how services get into images (bundle stages vs vendor downloads), service runtime, mirrors / Rystic, the opt-in Docker tests; mocks (protocol, isolation rules, lifecycle, handlers) and the Laminar layer (contents, size, which `lmnr` it installs)
