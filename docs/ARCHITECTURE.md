# Architecture

The router is a tool-calling loop in front of a local OpenAI-compatible model server. The model chooses tools. The application runs those tools. Numbers come from databases, dbt metrics, or mock backends.

## Runtime layers

```
Browser / CLI
    -> tester UI or router CLI
        -> router loop
            -> vLLM  (served name: router-slm, port 8000)
            -> tools
                -> SQLite CRM accounts, usage, products, quotes
                -> dbt MetricFlow on DuckDB
                -> trained usage forecast and recommenders
                -> quote agent
                -> observability collectors and observe.sqlite
            -> Observability dashboard
```

The model never opens a database and never writes SQL.

## Request path

1. The client sends a message plus session context: `session_id`, `tenant_id`, `user_id`.
2. The router builds a system prompt with the current tenant and that tenant's customer names.
3. The router sends the conversation and the tool schemas to `router-slm`.
4. The model either asks a clarifying question or returns a tool call.
5. The router validates the arguments and runs the matching implementation.
6. For `get_metric`, the router injects `tenant_id` from the session.
7. The tool result goes back to the model.
8. The model writes the user-facing reply from that result.

The loop stops after a final reply or after `MAX_TOOL_ITERATIONS`.

## Context the system actually uses

This prototype uses application context and a semantic layer. It does not use a vector database or document retriever.

| Context | Source | Used by |
|---|---|---|
| Conversation history | Router session | Model |
| Tenant id | UI or CLI session | Router, then `get_metric` |
| Customer names in the tenant | Billing DuckDB | System prompt |
| User and customer ids | Session | Mock quote agent |
| Tool schemas | `router/tools.py` and the dbt metric catalog | Model, every routing turn |
| Metric definitions | dbt YAML | Tool schema and final reply |
| Relative dates | Tool code, from the dataset's latest date | `get_metric` |
| Quote session state | Mock agent | Follow-up quote turns |
| Live serving and flow samples | vLLM metrics, GPU, host, `data/observe.sqlite` | Observability dashboard and `get_observability` |

## Tools and backends

| Tool | Backend | Real or mock |
|---|---|---|
| `query_data` | `data/crm.sqlite` | Real query |
| `list_metrics` | dbt metric catalog | Real catalog read |
| `get_metric` | MetricFlow on `data/billing.duckdb` | Real governed query |
| `compare_metric` | Two `get_metric` calls on `data/billing.duckdb` | Real governed query |
| `forecast_revenue` | Formula in `router/tools.py` | Mock |
| `simulate_price_change` | Formula in `router/tools.py` | Mock |
| `transaction_agent` | `router/mock_agent.py` | Mock quote agent |
| `find_usage_spikes` | SQL on `fct_usage` in `data/billing.duckdb` | Real spike check |
| `forecast_usage` | `data/crm_models/forecast.joblib` | Trained model |
| `recommend_products` | `data/crm_models/product_recommender.joblib` | Trained model |
| `recommend_subscription_plan` | `data/crm_models/plan_recommender.joblib` | Trained model |
| `transaction_agent` | `router/mock_agent.py` | Quote agent writing CRM quotes |
| `get_observability` | vLLM metrics, GPU, host, `data/observe.sqlite` | Live serving and flow snapshot |

## dbt path

Usage billing is the governed path:

1. `data/generate_usage.py` writes raw events and a rate card to DuckDB.
2. dbt staging models clean those tables.
3. `fct_usage` prices each event with the rate card in effect at event time.
4. The semantic model on `fct_usage` defines entities, dimensions, and metrics.
5. MetricFlow runs the named metric.
6. `get_metric` returns the value, definition, and resolved time range.

If MetricFlow is unavailable, `METRIC_ENGINE=fallback` uses the SQL templates in `analytics/metrics.yml`. The tool interface stays the same.

## Observability

Every chat, cancel, account create, and quote write is recorded in `data/observe.sqlite`. A background collector samples GPU, RAM, disk, and vLLM Prometheus metrics every 2 seconds.

The Observability tab polls `/api/observe`. Infra questions from the tester call `get_observability`, which returns the same live serving, queue, GPU, host, flow, and eval numbers. The model copies those values and does not invent them.

## Quote handoff

A create-quote request is a write. The router hands the conversation to the mock platform agent and passes later messages through until the agent finishes or the user cancels.

The mock agent collects customer, product, quantity, term, and region. A completed quote returns `Q-10042`. Cancel works at any quote stage.

## Model serving

`serve_model.sh` reads `ACTIVE_MODEL`, looks up the registry entry, and starts vLLM from the local weight directory. The OpenAI model name is always `router-slm`, so the router code does not change when the checkpoint changes.

## Ports

| Service | Default bind | Purpose |
|---|---|---|
| vLLM | `0.0.0.0:8000` | OpenAI-compatible model API |
| Tester UI | `0.0.0.0:8501` | Manual testing, architecture, observability, datastore |

## Registries

There is no separate tool server. The live registries are:

- `MODELS` in `config.py`
- tool schemas and `IMPLEMENTATIONS` in `router/tools.py`
- `OPERATIONS` in `router/router.py`
- the dbt metric catalog loaded by `router/semantic_tool.py`

The model learns the tools because the router sends the schemas on every routing turn.
