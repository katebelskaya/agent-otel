# Data

agent-otel trains nothing and downloads no dataset. The tests and the demo feed the SDKs scripted, synthetic
model responses written in this repo. The table lists every piece of data the repo holds and where it comes from.

| Data | Where | Source | License |
|---|---|---|---|
| Scripted model responses, token counts and tool results (the "weekend trip" workflow) | `demo/scenarios.py`, `tests/integrations/`, `js/demo.ts`, `js/test/` | written for this repo; the city, events and forecasts are invented | Apache-2.0 (this repo) |
| Default model prices | `src/agent_otel/data/pricing.yaml`, generated copy in `js/src/pricing.generated.ts` | public list prices, read on 2026-12-11 from OpenAI (`developers.openai.com/api/docs/pricing`), Anthropic (`platform.claude.com/docs/en/about-claude/pricing`, model ids from `platform.claude.com/docs/en/about-claude/models/overview`) and Google (`aistudio.google.com/docs/pricing`) | prices are facts restated with their source and date; no page text is copied |
| GenAI semantic-convention attribute names and enum values | `src/agent_otel/_registry.py`, `src/agent_otel/semconv.py` | `open-telemetry/semantic-conventions-genai`, release v0.1.0, `model/gen-ai/registry.yaml` | Apache-2.0 |
| Cost parity fixture | `js/test/fixtures/cost-cases.json` | computed by `agent_otel.PricingTable` from the YAML above | Apache-2.0 (this repo) |
| Demo output (traces, trees, results) | `out/` (not committed) | produced by `make demo` | Apache-2.0 (this repo) |

`pricing.yaml` records the source URL and the read date per provider, so every price traces to its page; override
entries with `AGENT_OTEL_PRICING_FILE` or `PricingTable.from_yaml`.
