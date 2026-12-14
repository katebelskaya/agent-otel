# Contributing to agent-otel

Bug reports, fixes and new SDK integrations are welcome. This guide covers the setup, the commands, the test gate
every change passes, and the conventions the code follows.

## Setup

- Python 3.12 through [uv](https://docs.astral.sh/uv/): `uv sync --all-extras` installs the package, the five
  agent SDKs and the development tools.
- Node 22.18 or later for the TypeScript package in `js/`: `make js-install`.
- No keys or accounts are needed for anything in the test suite or the demo. The live example reads `.env`
  (copy `.env.example`); `.env` is git-ignored and must never be committed.

## Commands

| Command | What it does |
|---|---|
| `make lint` | `ruff check`, `ruff format --check`, `mypy` |
| `make format` | `ruff format` and `ruff check --fix` |
| `make test` | `pytest`: unit tests, the SDK tests with scripted model providers, exporter tests against local collectors |
| `make demo` | the workflow on every SDK; span trees on the console, OTLP/JSON traces and the results table in `out/` |
| `make js-test` | type-check and test the TypeScript package |
| `make pricing-sync` | regenerate `js/src/pricing.generated.ts` and the cost fixture from `src/agent_otel/data/pricing.yaml` |
| `make check` | lint, test, demo and js-test |

## The test gate

A change is ready when `make check` passes. Tests and the demo run offline: no network, no keys, no accounts. A
check that needs a real provider or backend does not belong in the suite; describe it in the README instead, so
someone with access can run it by hand.

## How a change is made

1. Behavior changes start in `SPEC.md`: it is the contract, and the acceptance tests in section 11 follow it.
2. Then the tests, then the code until they pass.
3. Commits stay small, one concern each, with an imperative subject line ("Add ...", "Fix ...").

## Conventions

- Attribute names come from `agent_otel.semconv`. Integration code never spells a `gen_ai.*` string itself, so a
  change to the conventions is a change to one file.
- Integrations import their SDK lazily, so `import agent_otel` works with no SDK installed.
- SDK hooks run inside other people's applications: wrap them in `never_raise` so a telemetry bug can never break
  an agent run.
- Each integration is tested with the real SDK and a scripted provider at the network or transport boundary, not with
  hand-made copies of the SDK's objects. A test asserts the span tree, the key attributes, the cost, and zero
  findings from `agent_otel.conformance.check_spans`.
- Prices live in `src/agent_otel/data/pricing.yaml` with a source URL and a read date per provider. After an edit,
  run `make pricing-sync`; a test fails when the TypeScript table drifts from the YAML.
- The semantic-conventions pin is `semantic-conventions-genai` v0.1.0. Moving it means updating `SPEC.md`,
  running `scripts/sync_semconv.py`, and fixing whatever the conformance checker then finds.
- Style: ruff with a line length of 110, type hints on public functions, docstrings in plain English. Comments
  say why the code does something; the code already says what.

## Adding an SDK integration

1. Add the SDK's row to the mapping table in `SPEC.md` (section 3.1): which hook, and which SDK events become
   which spans.
2. Write the acceptance test in `tests/integrations/`. Script the provider where the SDK talks to it; the
   helpers in `agent_otel.testing` cover the `openai` client, LangChain chat models, ADK models and the Claude
   Agent SDK's CLI transport.
3. Add the module under `src/agent_otel/integrations/` and run `make test` until the tree, the costs and the
   conformance check pass.
4. Add the workflow to `demo/scenarios.py`, so the results table in the README covers the new SDK.
