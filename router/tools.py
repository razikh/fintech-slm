"""Tool schemas and implementations for CRM data, forecast, recommendations, and quotes."""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from config import MODEL_TOOL_ROW_LIMIT
from router.crm import (
    compact_recommendation,
    create_quote,
    ensure_crm,
    forecast_usage as crm_forecast_usage,
    recommend_products as crm_recommend_products,
    recommend_subscription_plan as crm_recommend_plan,
    resolve_account,
)
from router.mock_agent import handle_message

logger = logging.getLogger("router.transactions")

QuestionType = Literal["usage_gb", "usage_rows", "accounts"]
AccountType = Literal["retail", "healthcare", "enterprise"]
Horizon = Literal["next_week", "next_month", "next_3_months"]


class QueryDataInput(BaseModel):
    question_type: QuestionType
    filters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("filters")
    @classmethod
    def _filters_are_plain(cls, value: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "account_id",
            "account_name",
            "account_type",
            "region",
            "start_date",
            "end_date",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown filters: {sorted(unknown)}")
        return value


class ForecastUsageInput(BaseModel):
    account: str
    horizon: Horizon


class RecommendInput(BaseModel):
    account: str
    limit: int = Field(default=5, ge=1, le=8)


class TransactionInput(BaseModel):
    session_id: str
    message: str
    context: dict[str, Any] = Field(default_factory=dict)


ObserveTopic = Literal["serving", "queues", "gpu", "host", "flows", "recent", "evals", "all"]


class ObservabilityInput(BaseModel):
    topic: ObserveTopic = "all"


def _crm_conn() -> sqlite3.Connection:
    from config import CRM_DB

    ensure_crm()
    conn = sqlite3.connect(CRM_DB)
    conn.row_factory = sqlite3.Row
    return conn


def get_observability(topic: str = "all") -> dict[str, Any]:
    try:
        payload = ObservabilityInput(topic=topic or "all")
    except ValidationError as exc:
        return {
            "error": str(exc),
            "topics": ["serving", "queues", "gpu", "host", "flows", "recent", "evals", "all"],
        }
    from ui.observe import observability_tool

    return observability_tool(payload.topic)


def query_data(question_type: str, filters: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = QueryDataInput(question_type=question_type, filters=filters or {})
    clauses = []
    params: list[Any] = []
    mapping = {
        "account_id": "a.account_id",
        "account_type": "a.account_type",
        "region": "a.region",
    }
    for key, column in mapping.items():
        if payload.filters.get(key) not in (None, ""):
            clauses.append(f"{column} = ?")
            value = payload.filters[key]
            params.append(str(value).lower() if key != "account_id" else value)
    if payload.filters.get("account_name"):
        clauses.append("lower(a.name) LIKE ?")
        params.append(f"%{str(payload.filters['account_name']).lower()}%")
    if payload.question_type != "accounts":
        if payload.filters.get("start_date"):
            clauses.append("u.usage_date >= ?")
            params.append(str(payload.filters["start_date"])[:10])
        if payload.filters.get("end_date"):
            clauses.append("u.usage_date <= ?")
            params.append(str(payload.filters["end_date"])[:10])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = _crm_conn()
    try:
        if payload.question_type == "accounts":
            rows = [
                dict(row)
                for row in conn.execute(
                    f"""
                    SELECT a.account_id, a.name, a.account_type, a.region, a.status
                    FROM accounts a
                    {where}
                    ORDER BY a.name
                    """,
                    params,
                )
            ]
            row_count = len(rows)
            truncated = row_count > MODEL_TOOL_ROW_LIMIT
            return {
                "question_type": payload.question_type,
                "filters": payload.filters,
                "rows": rows[:MODEL_TOOL_ROW_LIMIT],
                "row_count": row_count,
                "truncated": truncated,
                "note": (
                    f"Showing {MODEL_TOOL_ROW_LIMIT} of {row_count} accounts."
                    if truncated
                    else ""
                ),
                "source": "crm accounts",
            }
        if payload.question_type == "usage_rows":
            row_count = conn.execute(
                f"""
                SELECT COUNT(*)
                FROM daily_usage u
                JOIN accounts a ON a.account_id = u.account_id
                {where}
                """,
                params,
            ).fetchone()[0]
            rows = [
                dict(row)
                for row in conn.execute(
                    f"""
                    SELECT a.account_id, a.name, a.account_type, u.usage_date, u.usage_gb
                    FROM daily_usage u
                    JOIN accounts a ON a.account_id = u.account_id
                    {where}
                    ORDER BY u.usage_date DESC, a.name
                    LIMIT ?
                    """,
                    [*params, MODEL_TOOL_ROW_LIMIT],
                )
            ]
            truncated = row_count > MODEL_TOOL_ROW_LIMIT
            return {
                "question_type": payload.question_type,
                "filters": payload.filters,
                "rows": rows,
                "row_count": row_count,
                "truncated": truncated,
                "note": (
                    f"Showing {MODEL_TOOL_ROW_LIMIT} of {row_count} rows. Ask for usage_gb if you need a total."
                    if truncated
                    else ""
                ),
                "source": "crm daily_usage",
            }
        row = conn.execute(
            f"""
            SELECT COALESCE(SUM(u.usage_gb), 0) AS value, COUNT(*) AS row_count
            FROM daily_usage u
            JOIN accounts a ON a.account_id = u.account_id
            {where}
            """,
            params,
        ).fetchone()
        return {
            "question_type": payload.question_type,
            "filters": payload.filters,
            "value": round(float(row["value"]), 2),
            "unit": "GB",
            "row_count": row["row_count"],
            "source": "crm daily_usage",
        }
    finally:
        conn.close()


def forecast_usage(account: str, horizon: str) -> dict[str, Any]:
    from router.crm import _normalize_horizon

    mapped = _normalize_horizon(horizon)
    payload = ForecastUsageInput(account=account, horizon=mapped)  # type: ignore[arg-type]
    return crm_forecast_usage(payload.account, payload.horizon)


def recommend_products(account: str, limit: int = 5) -> dict[str, Any]:
    payload = RecommendInput(account=account, limit=limit)
    return compact_recommendation(crm_recommend_products(payload.account, payload.limit))


def recommend_subscription_plan(account: str, limit: int = 3) -> dict[str, Any]:
    payload = RecommendInput(account=account, limit=limit)
    return compact_recommendation(crm_recommend_plan(payload.account, min(payload.limit, 5)))


def transaction_agent(session_id: str, message: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = TransactionInput(session_id=session_id, message=message, context=context or {})
    logger.info(
        "transaction_agent session_id=%s message=%r context=%s",
        payload.session_id,
        payload.message,
        json.dumps(payload.context, sort_keys=True),
    )
    return handle_message(payload.session_id, payload.message, payload.context)


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


QUERY_DATA_SCHEMA = _schema(
    "query_data",
    "Read historical internet usage or the account list from the CRM store. Use this for past usage questions. Do not use it for forecasts.",
    {
        "question_type": {
            "type": "string",
            "enum": ["usage_gb", "usage_rows", "accounts"],
            "description": "usage_gb for a total in GB, usage_rows for recent daily rows, accounts for the account list.",
        },
        "filters": {
            "type": "object",
            "description": "Optional filters: account_id, account_name, account_type (retail|healthcare|enterprise), region, start_date, end_date.",
            "properties": {
                "account_id": {"type": "string"},
                "account_name": {"type": "string"},
                "account_type": {"type": "string"},
                "region": {"type": "string"},
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
        },
    },
    ["question_type"],
)

FORECAST_SCHEMA = _schema(
    "forecast_usage",
    "Predict an account's internet usage in GB for next_week, next_month, or next_3_months, plus a low/medium/high band. Do not invent numbers yourself.",
    {
        "account": {"type": "string", "description": "Account id or company name."},
        "horizon": {
            "type": "string",
            "enum": ["next_week", "next_month", "next_3_months"],
            "description": "Forecast window. Ask if the user did not name one of these.",
        },
    },
    ["account", "horizon"],
)

RECOMMEND_PRODUCTS_SCHEMA = _schema(
    "recommend_products",
    "Recommend products for an account from purchase patterns and similar accounts. Use this before quoting a product.",
    {
        "account": {"type": "string", "description": "Account id or company name."},
        "limit": {"type": "integer", "description": "How many products to return. Defaults to 5."},
    },
    ["account"],
)

RECOMMEND_PLAN_SCHEMA = _schema(
    "recommend_subscription_plan",
    "Recommend a subscription plan for an account from similar accounts of the same type.",
    {
        "account": {"type": "string", "description": "Account id or company name."},
        "limit": {"type": "integer", "description": "How many plans to return. Defaults to 3."},
    },
    ["account"],
)

OBSERVABILITY_SCHEMA = _schema(
    "get_observability",
    "Read live model serving, queue, GPU, host, flow, recent-turn, or eval numbers. Use this for infra, latency, queue, GPU, health, or observability questions. Do not invent those values.",
    {
        "topic": {
            "type": "string",
            "enum": ["serving", "queues", "gpu", "host", "flows", "recent", "evals", "all"],
            "description": "serving for model health and latency, queues for running/waiting/KV cache, gpu for VRAM and utilization, host for RAM and disk, flows for router traffic, recent for latest turns, evals for saved model scores, all for a compact overview.",
        },
    },
    [],
)

TRANSACTION_SCHEMA = _schema(
    "transaction_agent",
    "Hand the conversation to the quote agent. Pass the user's words through. Do not collect quote fields yourself.",
    {
        "message": {"type": "string", "description": "The user's natural-language message, unchanged."},
        "context": {
            "type": "object",
            "description": "Optional customer_id, user_id, and tenant_id from the session.",
        },
    },
    ["message"],
)


IMPLEMENTATIONS = {
    "query_data": query_data,
    "forecast_usage": forecast_usage,
    "recommend_products": recommend_products,
    "recommend_subscription_plan": recommend_subscription_plan,
    "transaction_agent": transaction_agent,
    "get_observability": get_observability,
}


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name not in IMPLEMENTATIONS:
        return {"error": f"Unknown tool {name}"}
    try:
        return IMPLEMENTATIONS[name](**arguments)
    except (ValidationError, TypeError, ValueError) as exc:
        return {"error": str(exc)}


# Re-exported so the quote agent can persist a confirmed CRM quote.
save_quote = create_quote
lookup_account = resolve_account
