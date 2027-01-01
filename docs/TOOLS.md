# Tools and metrics

The model sees tool schemas. The router runs the matching Python function. Real services can replace the mocks later without changing the router loop.

## Tool list

### `query_data`

Reads historical internet usage or the account list from `data/crm.sqlite`.

The model chooses:

- `question_type`: `usage_gb`, `usage_rows`, or `accounts`
- optional filters: `account_id`, `account_name`, `account_type`, `region`, `start_date`, `end_date`

This is a database query. It is not a forecasting model.

### `list_metrics`

Returns the governed metric catalog: name, definition, and allowed dimensions.

The catalog is loaded from the dbt YAML so the list shown to the model stays aligned with the semantic layer.

### `get_metric`

Runs one governed metric.

The model chooses:

- metric name
- time range
- optional `group_by`
- optional filters: customer, agent, plan, event type

The tool:

- rejects unknown metric names and lists the valid ones
- rejects dimensions that the metric does not allow
- resolves relative dates such as `last_month` in code
- injects `tenant_id` from the session
- ignores any tenant value the model tries to supply
- runs MetricFlow, or the fallback SQL registry if MetricFlow is unavailable

The result includes the metric definition and the resolved dates. The model is instructed to copy the returned value and quote the definition.

### `compare_metric`

Runs `get_metric` for two periods and returns both values plus the percent change. Use this instead of calling `get_metric` twice and computing the change in the reply.

The model chooses:

- metric name
- `current_range` and `previous_range`, each in the same form as `get_metric`'s `time_range`, for example `this_quarter` and `last_quarter`
- optional filters: customer, agent, plan, event type

The tool returns an error if the previous period does not end before the current one starts.

Same tenant and catalog rules as `get_metric`, since it calls that function internally for each period.

### `forecast_revenue`
### `forecast_usage`

Runs the trained usage model in `data/crm_models/forecast.joblib`.

The model must supply:

- `account`: account id or company name
- `horizon`: `next_week`, `next_month`, or `next_3_months`

The tool returns predicted internet usage in GB and a `low`, `medium`, or `high` band.

### `recommend_products`

Runs the product recommender. It finds similar accounts and purchase patterns, then returns products that match the account type.

### `recommend_subscription_plan`

Runs the plan recommender. It looks at similar accounts of the same type and returns subscription plans.

### `find_usage_spikes`

Finds customer months whose billing usage is at least `SPIKE_THRESHOLD` times the median of that customer's previous `SPIKE_BASELINE_MONTHS` months.

The model chooses:

- `time_range`
- optional customer, event type, or measure

The tool injects the session tenant and uses the threshold from config. Set `ENABLE_SPIKE_TOOL=0` to hide it from the model.

### `get_observability`

Reads live model serving, queues, GPU, host, router flows, recent turns, or saved evals.

The model chooses a `topic`:

- `serving` for health, TTFT, end-to-end latency, prefix hits, and token counts
- `queues` for running requests, waiting requests, and KV cache
- `gpu` for VRAM and utilization
- `host` for RAM, disk, and store readiness
- `flows` for recent router traffic and latency
- `recent` for the latest turns
- `evals` for saved model scores
- `all` for a compact overview

The tool scrapes vLLM metrics and the host, then reads `data/observe.sqlite`. The model must copy the returned numbers.

### `transaction_agent`

Hands the conversation to the quote agent. The router injects `session_id` and session context. The agent collects the account, product, and quantity, asks for confirmation, and writes the quote to `data/crm.sqlite`.

## dbt metrics

Defined in `analytics/models/marts/fct_usage.yml`:

| Metric | Meaning |
|---|---|
| `billable_units` | Sum of usage event units in the period |
| `billable_amount` | Units times the rate-card price effective at event time |
| `active_agents` | Distinct agents with at least one event in the period |
| `avg_amount_per_agent` | Billable amount divided by active agents |
| `usage_growth_mom` | Month-over-month change in billable units |

`analytics/VERIFY.md` compares each MetricFlow result with hand-written SQL.

## Tenant isolation

Tenants in the synthetic billing data:

- `tenant_a`: customers include Acme, ZeroCo, UpgradeCo
- `tenant_b`: includes BetaOnly
- `tenant_c`: outlier tenant

Customer names are not tenants. A tenant A user asking about Acme is a same-tenant request.

If a tenant A user asks for BetaOnly, `get_metric` still filters to tenant A. The reply must not contain tenant B values.

## What the model is not allowed to do

- Write SQL
- Invent a metric that is not in the catalog
- Guess a missing forecast tier, horizon, or price change
- Compute a new number that the tool did not return
- Choose the tenant

If a required field is missing, the model should ask.
