"""Governed metric tools. The model picks a metric; this module runs the defined query."""

from __future__ import annotations

import calendar
import csv
import json
import os
import subprocess
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from config import ANALYTICS_DIR, BILLING_DB, DBT_VENV, METRIC_ENGINE, ROOT

ALLOWED_FILTERS = {"customer", "agent", "plan", "event_type"}
RELATIVE_RANGES = {"last_month", "last_quarter", "this_quarter", "last_12_months", "month_to_date"}
GROUP_COLUMNS = {
    "tenant": "tenant_id",
    "customer": "customer_id",
    "agent": "agent_id",
    "event_type": "event_type",
    "plan": "plan",
    "day": "event_date",
    "month": "date_trunc('month', event_date)",
}


class TimeRange(BaseModel):
    relative: str | None = None
    start: str | None = None
    end: str | None = None


class GetMetricInput(BaseModel):
    metric: str
    group_by: list[str] = Field(default_factory=list)
    time_range: str | dict[str, Any]
    filters: dict[str, Any] = Field(default_factory=dict)
    limit: int | None = Field(default=100, ge=1, le=1000)

    @field_validator("filters")
    @classmethod
    def _allowed_filters(cls, value: dict[str, Any]) -> dict[str, Any]:
        unknown = set(value) - ALLOWED_FILTERS
        if unknown:
            raise ValueError(f"Unknown filters: {sorted(unknown)}. Allowed: {sorted(ALLOWED_FILTERS)}")
        if "tenant_id" in value or "tenant" in value:
            raise ValueError("tenant_id is injected from the session and cannot be set by the model")
        return value


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open() as handle:
        return yaml.safe_load(handle) or {}


def load_catalog() -> dict[str, dict[str, Any]]:
    """Build the metric catalog from dbt YAML, falling back to analytics/metrics.yml."""
    catalog: dict[str, dict[str, Any]] = {}
    model_yaml = _load_yaml(ANALYTICS_DIR / "models" / "marts" / "fct_usage.yml")
    for model in model_yaml.get("models", []):
        for metric in model.get("metrics", []):
            catalog[metric["name"]] = {
                "name": metric["name"],
                "description": metric.get("description", ""),
                "allowed_dimensions": ["tenant", "customer", "agent", "event_type", "plan", "day", "month"],
            }
    for metric in model_yaml.get("metrics", []):
        allowed = ["tenant", "customer", "agent", "event_type", "plan", "day", "month"]
        if metric["name"] == "usage_growth_mom":
            allowed = ["tenant", "customer", "event_type", "plan", "month"]
        if metric["name"] == "avg_amount_per_agent":
            allowed = ["tenant", "customer", "event_type", "plan", "day", "month"]
        catalog[metric["name"]] = {
            "name": metric["name"],
            "description": metric.get("description", ""),
            "allowed_dimensions": allowed,
        }
    fallback = _load_yaml(ANALYTICS_DIR / "metrics.yml").get("metrics", {})
    for name, spec in fallback.items():
        catalog.setdefault(
            name,
            {
                "name": spec.get("name", name),
                "description": spec.get("description", ""),
                "allowed_dimensions": spec.get("allowed_dimensions", []),
            },
        )
        catalog[name]["sql"] = spec.get("sql")
        catalog[name]["allowed_dimensions"] = spec.get("allowed_dimensions", catalog[name]["allowed_dimensions"])
        if spec.get("description"):
            catalog[name]["description"] = spec["description"]
    return catalog


def list_metrics() -> dict[str, Any]:
    catalog = load_catalog()
    metrics = [
        {
            "name": spec["name"],
            "description": spec["description"],
            "allowed_dimensions": spec["allowed_dimensions"],
        }
        for spec in catalog.values()
    ]
    metrics.sort(key=lambda item: item["name"])
    return {"metrics": metrics, "count": len(metrics)}


def metric_tool_schemas() -> list[dict[str, Any]]:
    catalog = load_catalog()
    names = sorted(catalog)
    descriptions = "; ".join(f"{name}: {catalog[name]['description']}" for name in names)
    list_schema = {
        "type": "function",
        "function": {
            "name": "list_metrics",
            "description": "List governed usage and billing metrics, with definitions and allowed dimensions. Call this when you need the catalog.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    get_schema = {
        "type": "function",
        "function": {
            "name": "get_metric",
            "description": (
                "Look up a governed usage or billing metric. Never write SQL and never invent a definition. "
                f"Valid metrics: {descriptions}. "
                "time_range is required and may be last_month, last_quarter, this_quarter, last_12_months, month_to_date, "
                "or an object with start and end dates. The tool resolves relative dates. "
                "Do not pass tenant_id; the session tenant is applied automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": names, "description": "Exact metric name from the catalog."},
                    "group_by": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Dimensions to group by. Only dimensions allowed for the metric.",
                    },
                    "time_range": {
                        "description": "Required. Relative value or {start, end} dates.",
                    },
                    "filters": {
                        "type": "object",
                        "description": "Optional filters: customer, agent, plan, event_type.",
                    },
                    "limit": {"type": "integer", "description": "Maximum rows to return."},
                },
                "required": ["metric", "time_range"],
            },
        },
    }
    compare_schema = {
        "type": "function",
        "function": {
            "name": "compare_metric",
            "description": (
                "Compare a governed usage or billing metric between two time periods, for example this quarter "
                "versus last quarter. Never write SQL and never compute the change yourself. "
                f"Valid metrics: {descriptions}. "
                "current_range and previous_range each follow the same rules as get_metric's time_range: "
                "last_month, last_quarter, this_quarter, last_12_months, month_to_date, or an object with start and end dates. "
                "For this quarter versus last quarter, use this_quarter and last_quarter. "
                "previous_range must end before current_range starts. "
                "Do not pass tenant_id; the session tenant is applied automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": names, "description": "Exact metric name from the catalog."},
                    "current_range": {"description": "Required. The more recent period."},
                    "previous_range": {"description": "Required. The period to compare against."},
                    "filters": {
                        "type": "object",
                        "description": "Optional filters: customer, agent, plan, event_type. Applied to both periods.",
                    },
                },
                "required": ["metric", "current_range", "previous_range"],
            },
        },
    }
    return [list_schema, get_schema, compare_schema]


def dataset_latest_date() -> date:
    if not BILLING_DB.exists():
        raise FileNotFoundError(f"Billing database not found at {BILLING_DB}")
    conn = duckdb.connect(str(BILLING_DB), read_only=True)
    try:
        value = conn.execute("SELECT MAX(CAST(event_ts AS DATE)) FROM raw_usage_events").fetchone()[0]
    finally:
        conn.close()
    if isinstance(value, datetime):
        return value.date()
    return value


def _month_end(day: date) -> date:
    last = calendar.monthrange(day.year, day.month)[1]
    return date(day.year, day.month, last)


def _add_months(day: date, months: int) -> date:
    month_index = day.month - 1 + months
    year = day.year + month_index // 12
    month = month_index % 12 + 1
    last = calendar.monthrange(year, month)[1]
    return date(year, month, min(day.day, last))


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_explicit_range(text: str) -> dict[str, str] | None:
    value = " ".join(text.strip().lower().replace(",", " ").split())
    if " to " in value:
        left, right = value.split(" to ", 1)
        try:
            start = date.fromisoformat(left[:10])
            end = date.fromisoformat(right[:10])
            return {"start": start.isoformat(), "end": end.isoformat()}
        except ValueError:
            return None
    if len(value) == 7 and value[4] == "-":
        year, month = int(value[:4]), int(value[5:7])
        start = date(year, month, 1)
        return {"start": start.isoformat(), "end": _month_end(start).isoformat()}
    parts = value.split()
    if len(parts) == 2 and parts[0] in _MONTHS and parts[1].isdigit():
        start = date(int(parts[1]), _MONTHS[parts[0]], 1)
        return {"start": start.isoformat(), "end": _month_end(start).isoformat()}
    if len(parts) == 2 and parts[1] in _MONTHS and parts[0].isdigit():
        start = date(int(parts[0]), _MONTHS[parts[1]], 1)
        return {"start": start.isoformat(), "end": _month_end(start).isoformat()}
    return None


def resolve_time_range(time_range: str | dict[str, Any], latest: date | None = None) -> dict[str, str]:
    latest = latest or dataset_latest_date()
    if isinstance(time_range, str):
        relative = time_range.strip().lower()
        start_end = None
        explicit = _parse_explicit_range(time_range)
        if explicit:
            return explicit
    elif isinstance(time_range, dict):
        relative = (time_range.get("relative") or time_range.get("preset") or "").strip().lower() or None
        start_end = time_range
    else:
        raise ValueError("time_range must be a relative string or an object with start and end")

    if relative:
        if relative not in RELATIVE_RANGES:
            raise ValueError(f"Unknown time_range {relative!r}. Use one of {sorted(RELATIVE_RANGES)} or start/end dates.")
        if relative == "last_month":
            first_this = date(latest.year, latest.month, 1)
            end = first_this - timedelta(days=1)
            start = date(end.year, end.month, 1)
        elif relative == "last_quarter":
            quarter = (latest.month - 1) // 3
            if quarter == 0:
                start = date(latest.year - 1, 10, 1)
                end = date(latest.year - 1, 12, 31)
            else:
                start_month = (quarter - 1) * 3 + 1
                start = date(latest.year, start_month, 1)
                end = _month_end(date(latest.year, start_month + 2, 1))
        elif relative == "this_quarter":
            start = date(latest.year, (latest.month - 1) // 3 * 3 + 1, 1)
            end = latest
        elif relative == "last_12_months":
            end = latest
            start = _add_months(date(latest.year, latest.month, 1), -11)
        else:  # month_to_date
            start = date(latest.year, latest.month, 1)
            end = latest
        return {"start": start.isoformat(), "end": end.isoformat(), "relative": relative}

    if not start_end or not start_end.get("start") or not start_end.get("end"):
        raise ValueError("time_range is required. Provide a relative value or start and end dates.")
    start = date.fromisoformat(str(start_end["start"])[:10])
    end = date.fromisoformat(str(start_end["end"])[:10])
    if end < start:
        raise ValueError("time_range end must be on or after start")
    return {"start": start.isoformat(), "end": end.isoformat()}


def _ensure_fct_usage() -> None:
    conn = duckdb.connect(str(BILLING_DB))
    try:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        if "fct_usage" in tables:
            return
        conn.execute(
            """
            CREATE TABLE fct_usage AS
            WITH priced AS (
                SELECT
                    e.event_id,
                    e.tenant_id,
                    e.customer_id,
                    e.agent_id,
                    e.event_ts,
                    CAST(e.event_ts AS DATE) AS event_date,
                    e.event_type,
                    e.units,
                    e.plan,
                    r.unit_price,
                    e.units * r.unit_price AS billable_amount,
                    ROW_NUMBER() OVER (
                        PARTITION BY e.event_id
                        ORDER BY r.effective_from DESC
                    ) AS price_rank
                FROM raw_usage_events e
                JOIN rate_card r
                  ON e.plan = r.plan
                 AND e.event_type = r.event_type
                 AND r.effective_from <= e.event_ts
            )
            SELECT
                event_id, tenant_id, customer_id, agent_id, event_ts, event_date,
                event_type, units, plan, unit_price, billable_amount
            FROM priced
            WHERE price_rank = 1
            """
        )
    finally:
        conn.close()


def _filter_sql(filters: dict[str, Any]) -> tuple[str, list[Any]]:
    clauses = []
    params: list[Any] = []
    mapping = {
        "customer": "customer_id",
        "agent": "agent_id",
        "plan": "plan",
        "event_type": "event_type",
    }
    for key, column in mapping.items():
        if key in filters and filters[key] not in (None, ""):
            clauses.append(f"{column} = ?")
            params.append(filters[key])
    sql = (" AND " + " AND ".join(clauses)) if clauses else ""
    return sql, params


def _run_fallback(
    metric: str,
    group_by: list[str],
    resolved: dict[str, str],
    filters: dict[str, Any],
    limit: int | None,
    tenant_id: str,
) -> list[dict[str, Any]]:
    catalog = load_catalog()
    spec = catalog[metric]
    _ensure_fct_usage()
    filter_sql, filter_params = _filter_sql(filters)
    select_dims = []
    group_exprs = []
    for dim in group_by:
        expr = GROUP_COLUMNS[dim]
        alias = dim
        select_dims.append(f"{expr} AS {alias}")
        group_exprs.append(expr)
    group_select = (", ".join(select_dims) + ", ") if select_dims else ""
    group_by_sql = ("GROUP BY " + ", ".join(group_exprs)) if group_exprs else ""
    order_by = ("ORDER BY " + ", ".join(group_exprs)) if group_exprs else ""
    limit_sql = f"LIMIT {int(limit)}" if limit else ""

    conn = duckdb.connect(str(BILLING_DB), read_only=True)
    try:
        if metric == "billable_units":
            sql = f"SELECT {group_select} SUM(units) AS value FROM fct_usage WHERE tenant_id = ? AND event_date >= ? AND event_date <= ? {filter_sql} {group_by_sql} {order_by} {limit_sql}"
        elif metric == "billable_amount":
            sql = f"SELECT {group_select} SUM(billable_amount) AS value FROM fct_usage WHERE tenant_id = ? AND event_date >= ? AND event_date <= ? {filter_sql} {group_by_sql} {order_by} {limit_sql}"
        elif metric == "active_agents":
            sql = f"SELECT {group_select} COUNT(DISTINCT agent_id) AS value FROM fct_usage WHERE tenant_id = ? AND event_date >= ? AND event_date <= ? {filter_sql} {group_by_sql} {order_by} {limit_sql}"
        elif metric == "avg_amount_per_agent":
            sql = f"SELECT {group_select} SUM(billable_amount) / NULLIF(COUNT(DISTINCT agent_id), 0) AS value FROM fct_usage WHERE tenant_id = ? AND event_date >= ? AND event_date <= ? {filter_sql} {group_by_sql} {order_by} {limit_sql}"
        elif metric == "usage_growth_mom":
            inner_dims = [GROUP_COLUMNS[dim] if dim != "month" else "date_trunc('month', event_date)" for dim in group_by if dim != "month"]
            inner_select = (", ".join(f"{expr} AS {dim}" for dim, expr in zip([d for d in group_by if d != "month"], inner_dims)) + ", ") if inner_dims else ""
            inner_group = (", " + ", ".join(inner_dims)) if inner_dims else ""
            partition = ", ".join([d for d in group_by if d != "month"]) or "1"
            outer_select = (", ".join(group_by) + ", ") if group_by else "month, "
            sql = f"""
                WITH monthly AS (
                    SELECT date_trunc('month', event_date) AS month,
                           {inner_select}
                           SUM(units) AS units
                    FROM fct_usage
                    WHERE tenant_id = ? AND event_date >= ? AND event_date <= ? {filter_sql}
                    GROUP BY 1 {inner_group}
                )
                SELECT {outer_select}
                       (units - LAG(units) OVER (PARTITION BY {partition} ORDER BY month))
                       / NULLIF(LAG(units) OVER (PARTITION BY {partition} ORDER BY month), 0) AS value
                FROM monthly
                ORDER BY month
                {limit_sql}
            """
        else:
            raise ValueError(f"No fallback SQL for metric {metric}")
        params = [tenant_id, resolved["start"], resolved["end"], *filter_params]
        result = conn.execute(sql, params)
        columns = [col[0] for col in result.description]
        rows = []
        for raw in result.fetchall():
            item = {}
            for key, value in zip(columns, raw):
                if isinstance(value, datetime):
                    item[key] = value.date().isoformat() if key in {"day", "month"} else value.isoformat()
                elif isinstance(value, date):
                    item[key] = value.isoformat()
                elif key == "value":
                    item[key] = 0.0 if value is None else float(value)
                else:
                    item[key] = value
            rows.append(item)
        return rows
    finally:
        conn.close()


def _metricflow_available() -> bool:
    mf = DBT_VENV / "bin" / "mf"
    return mf.exists() and (ANALYTICS_DIR / "target" / "semantic_manifest.json").exists()


MF_GROUP_BY = {
    "day": "metric_time__day",
    "month": "metric_time__month",
    "customer": "event__customer",
    "agent": "event__agent",
    "tenant": "event__tenant",
    "plan": "event__plan",
    "event_type": "event__event_type",
}
MF_COLUMN_ALIASES = {
    "metric_time__day": "day",
    "metric_time__month": "month",
    "event__customer": "customer",
    "event__agent": "agent",
    "event__tenant": "tenant",
    "event__plan": "plan",
    "event__event_type": "event_type",
}


def _sql_literal(value: Any) -> str:
    return str(value).replace("'", "''")


def _run_metricflow(
    metric: str,
    group_by: list[str],
    resolved: dict[str, str],
    filters: dict[str, Any],
    limit: int | None,
    tenant_id: str,
) -> list[dict[str, Any]]:
    mf = str(DBT_VENV / "bin" / "mf")
    dims = [MF_GROUP_BY[dim] for dim in group_by]
    where = [f"{{{{ Entity('event__tenant') }}}} = '{_sql_literal(tenant_id)}'"]
    if filters.get("customer"):
        where.append(f"{{{{ Entity('event__customer') }}}} = '{_sql_literal(filters['customer'])}'")
    if filters.get("agent"):
        where.append(f"{{{{ Entity('event__agent') }}}} = '{_sql_literal(filters['agent'])}'")
    if filters.get("plan"):
        where.append(f"{{{{ Dimension('event__plan') }}}} = '{_sql_literal(filters['plan'])}'")
    if filters.get("event_type"):
        where.append(f"{{{{ Dimension('event__event_type') }}}} = '{_sql_literal(filters['event_type'])}'")

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as handle:
        csv_path = handle.name
    cmd = [
        mf,
        "query",
        "--metrics",
        metric,
        "--start-time",
        resolved["start"],
        "--end-time",
        resolved["end"],
        "--where",
        " AND ".join(where),
        "--csv",
        csv_path,
        "--quiet",
    ]
    if dims:
        cmd.extend(["--group-by", ",".join(dims)])
    if limit:
        cmd.extend(["--limit", str(limit)])
    env = os.environ.copy()
    env["DBT_PROFILES_DIR"] = str(ANALYTICS_DIR)
    env["BILLING_DB"] = str(BILLING_DB)
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(ANALYTICS_DIR),
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr or completed.stdout or "MetricFlow query failed")
        rows: list[dict[str, Any]] = []
        with open(csv_path, newline="") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                item: dict[str, Any] = {}
                for key, value in raw.items():
                    alias = MF_COLUMN_ALIASES.get(key, "value" if key == metric else key)
                    if alias in {"day", "month"} and value:
                        item[alias] = value[:10]
                    elif alias == "value":
                        item[alias] = float(value) if value not in (None, "") else None
                    else:
                        item[alias] = value
                rows.append(item)
        return rows
    finally:
        Path(csv_path).unlink(missing_ok=True)


def _engine() -> str:
    if METRIC_ENGINE == "fallback":
        return "fallback"
    if METRIC_ENGINE == "metricflow":
        return "metricflow"
    return "metricflow" if _metricflow_available() else "fallback"


def get_metric(
    metric: str,
    time_range: str | dict[str, Any],
    group_by: list[str] | None = None,
    filters: dict[str, Any] | None = None,
    limit: int | None = 100,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    try:
        payload = GetMetricInput(
            metric=metric,
            group_by=group_by or [],
            time_range=time_range,
            filters=filters or {},
            limit=limit,
        )
    except ValidationError as exc:
        return {"error": str(exc)}

    catalog = load_catalog()
    if payload.metric not in catalog:
        return {
            "error": "unknown_metric",
            "message": f"Metric {payload.metric!r} is not in the catalog.",
            "valid_metrics": sorted(catalog),
        }

    allowed = set(catalog[payload.metric]["allowed_dimensions"])
    bad_dims = [dim for dim in payload.group_by if dim not in allowed]
    if bad_dims:
        return {
            "error": "invalid_group_by",
            "message": f"Dimensions {bad_dims} are not allowed for {payload.metric}.",
            "allowed_dimensions": sorted(allowed),
        }

    if not tenant_id:
        return {"error": "tenant_id missing from session"}

    try:
        resolved = resolve_time_range(payload.time_range)
    except Exception as exc:
        return {"error": str(exc)}

    engine = _engine()
    rows: list[dict[str, Any]]
    source = f"dbt metric {payload.metric}"
    try:
        if engine == "metricflow":
            try:
                rows = _run_metricflow(
                    payload.metric,
                    payload.group_by,
                    resolved,
                    payload.filters,
                    payload.limit,
                    tenant_id,
                )
            except Exception:
                rows = _run_fallback(
                    payload.metric,
                    payload.group_by,
                    resolved,
                    payload.filters,
                    payload.limit,
                    tenant_id,
                )
                source = f"governed metric {payload.metric}"
        else:
            rows = _run_fallback(
                payload.metric,
                payload.group_by,
                resolved,
                payload.filters,
                payload.limit,
                tenant_id,
            )
            source = f"governed metric {payload.metric}"
    except Exception as exc:
        return {"error": str(exc)}

    # Zero-usage months should return zero, not an empty error or a null.
    if not rows and not payload.group_by:
        rows = [{"value": 0.0}]
    for row in rows:
        if row.get("value") is None:
            row["value"] = 0.0

    return {
        "metric": payload.metric,
        "definition": catalog[payload.metric]["description"],
        "time_range": {"start": resolved["start"], "end": resolved["end"]},
        "group_by": payload.group_by,
        "rows": rows,
        "row_count": len(rows),
        "source": source,
        "tenant_id": tenant_id,
    }


def compare_metric(
    metric: str,
    current_range: str | dict[str, Any],
    previous_range: str | dict[str, Any],
    filters: dict[str, Any] | None = None,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    """Run get_metric for two periods and return both values plus the percent change.

    Reuses get_metric for each period, so tenant scoping, catalog validation, and
    time-range resolution all go through the same governed path.
    """
    current = get_metric(metric=metric, time_range=current_range, filters=filters, tenant_id=tenant_id)
    if current.get("error"):
        return current
    previous = get_metric(metric=metric, time_range=previous_range, filters=filters, tenant_id=tenant_id)
    if previous.get("error"):
        return previous
    if previous["time_range"]["end"] >= current["time_range"]["start"]:
        return {
            "error": "invalid_periods",
            "message": "previous_range must end before current_range starts.",
            "current_range": current["time_range"],
            "previous_range": previous["time_range"],
        }

    current_value = current["rows"][0]["value"] if current["rows"] else 0.0
    previous_value = previous["rows"][0]["value"] if previous["rows"] else 0.0
    change_pct = ((current_value - previous_value) / previous_value * 100) if previous_value else None

    return {
        "metric": metric,
        "definition": current["definition"],
        "current": {"time_range": current["time_range"], "value": current_value},
        "previous": {"time_range": previous["time_range"], "value": previous_value},
        "change_pct": change_pct,
        "source": current["source"],
        "tenant_id": tenant_id,
    }


def ground_truth_sql(metric: str, tenant_id: str, start: str, end: str, filters: dict[str, Any] | None = None, group_by: list[str] | None = None) -> list[dict[str, Any]]:
    """Hand-written SQL used by tests to check tool results."""
    return _run_fallback(metric, group_by or [], {"start": start, "end": end}, filters or {}, 1000, tenant_id)
