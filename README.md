# Kaizen — multi-agent decision copilot for D2C brands (MVP)

A team of AI agents that turns an Indian D2C brand's scattered data into weekly, evidence-backed decisions on
pricing, inventory, competitors and cash. Every number shown comes from a recorded tool calculation and links
back to source rows, a document page or a URL.

> **Demo data is synthetic.** `kaizen/data/synthetic.py` generates a fictional beauty brand ("Glow & Co")
> with realistic D2C patterns: festive seasonality, a marketplace mega-sale, COD RTO, discount spikes, rising Meta
> CPMs and marketplace settlement lags. The competitors (DermaLeaf, SkinVeda, PureRoot) and their report PDF are
> fictional too.

## Quick start

```bash
pip install -r requirements.txt
python -m kaizen init-demo          # generate the synthetic brand and ingest it through the real pipeline
python -m kaizen brief              # Flow B: weekly brief (also written to data/reports/)
python -m kaizen ask "Can we raise the price of our 200 ml serum by 8% without losing volume?"
python -m kaizen alerts             # Flow C: proactive alerts
streamlit run kaizen/app/dashboard.py
python -m pytest -q
```

### Static site (Netlify)

Netlify only serves files, so `netlify.toml` runs `python -m kaizen export` at build time: it generates the
synthetic brand, runs the agents and the critic, and publishes read-only HTML pages with the same evidence trail.
Asking your own question, uploads and profile edits need the Python server (the Streamlit dashboard).

DuckDB allows one writer per file: stop the dashboard before running CLI commands against the same warehouse.

### Models

The system runs end to end with **no model at all** (`KAIZEN_LLM_MODE=offline`). Agents work from deterministic
tools and templates, so the numbers are identical in every mode. Models only add routing for ambiguous questions,
fluent summaries and a semantic critic pass.

| Tier | Used for | How to enable |
|---|---|---|
| Local, Qwen3-4B via Ollama | brief writing, tagging, PII-sensitive work | `ollama pull qwen3:4b` |
| Cloud, Claude (`claude-opus-5-5`) | orchestration of ambiguous questions, the critic's semantic check, Q&A answers | `ANTHROPIC_API_KEY` or `ant auth login` |
| Template | fallback whenever a tier is down or the budget is spent | always on |

Settings are in `.env.example`. The router (`kaizen/llm/router.py`) never sends `sensitivity="pii"` work to the
cloud, logs every call's tokens and cost in `run_log`, and stops using the cloud once `KAIZEN_MONTHLY_BUDGET_INR`
is spent. Cloud calls use adaptive thinking, low effort, JSON-schema outputs where needed, and server-side refusal
fallbacks (`fallbacks: "default"`).

## Architecture

```
 sources ──► 4 ingestion agents ──► DuckDB warehouse + doc_chunk vectors ──► change events
             (internal, structured,        │
              document, web & news)        ▼
                                   Orchestrator (LangGraph)
                         plan ──► analysts in parallel ──► critic ──► compose
                                  pricing · inventory       │  ▲        │
                                  cash · market             └──┘        ▼
                                  (call the tool service)   retry    briefing agent
                                                            rejected  → brief / answer / alerts
```

| Path | What it is |
|---|---|
| `kaizen/ingestion/` | The 7-step pipeline (manifest → parse → map + SKU reconcile → validate → redact → store → change event), source templates, PDF chunking and vector search, PII redaction |
| `kaizen/warehouse/schema.sql` | Canonical schema plus `evidence`, `calculation`, `finding`, `recommendation`, `run_log`, `brief` |
| `kaizen/tools/metrics.py` | Pure metric functions with formulas: contribution margin, margin bridge, elasticity, price scenario, demand forecast, reorder point, 13-week cash, receivables ageing, DSCR, current ratio |
| `kaizen/tools/service.py` | Tool service: queries the warehouse, calls metrics, records a `calculation` and `evidence` for every number |
| `kaizen/agents/` | Pricing, inventory, cash and market analysts; critic; briefing agent; orchestrator |
| `kaizen/app/dashboard.py` | Streamlit dashboard: KPI cards, brief, Q&A box, evidence drawer, alerts, reorder and cash, recommendations, data sources and upload, SKU mapping, business profile, run log |

**Handoff contract.** Agents exchange `Finding`s:
`{claim, evidence_ids, calculation_ids, confidence, recommended_action}`. Claims are templates whose placeholders
are filled only from figures bound to a `calc_id`. That makes the critic's checks mechanical:

1. each figure equals the recorded calculation's output (or input);
2. no other number appears in the claim or the action;
3. every evidence id exists; a finding without evidence becomes a *hypothesis*;
4. stale data or unmapped SKUs lower the confidence label automatically;
5. optionally, one batched cloud check of wording against figures (it can only downgrade).

## PRD coverage (P0)

| ID | Status | Where |
|---|---|---|
| FR-01 upload CSV / Excel / PDF, auto-detect type | ✅ (Google Sheets connector not yet: export to CSV) | `ingestion/templates.py`, dashboard → Data sources |
| FR-02 order import + SKU mapping screen | ✅ | `ingestion/skumap.py`, dashboard → SKU mapping |
| FR-03 data-quality flags + freshness | ✅ | `ingestion/pipeline.py` |
| FR-06 business profile | ✅ | `config.py`, dashboard → Business profile |
| FR-07 natural-language Q&A routed to agents | ✅ | `agents/orchestrator.py` |
| FR-08 weekly brief, top 5 ranked by rupee impact | ✅ | `agents/briefing.py` |
| FR-09 every number from a tool call, formula and inputs visible | ✅ | `tools/service.py`, evidence drawer |
| FR-10 every claim links to evidence | ✅ | `evidence` table, evidence drawer |
| FR-11 confidence label with a one-line reason | ✅ | agents and critic |
| FR-12 reorder list | ✅ | `agents/inventory.py` |
| FR-13 13-week cash forecast, runway, receivables ageing | ✅ | `agents/cash.py` |
| FR-16 web dashboard | ✅ | `app/dashboard.py` |

Already present from P1 / P2: FR-05 (PDF page citations), FR-14 (price scenario), FR-15 (alert thresholds in the
profile), FR-19 (mark done or dismissed), FR-20 (run-log viewer), and a weekly scheduler (`python -m kaizen schedule`).

**Not built yet:** Google Sheets read/write (FR-17), PDF email reports and the investor summary (FR-18), the web and
RSS watchlist fetcher (FR-04: the market feed is a CSV for now), Hindi brief (FR-21), and the 40-question benchmark
with its 5-configuration comparison.

## Adding a real data source

Add a `Template` to `kaizen/ingestion/templates.py`: a header signature plus a mapper to the canonical tables.
The pipeline then provides manifest, validation, redaction, SKU reconciliation, dedupe and change events for it.
