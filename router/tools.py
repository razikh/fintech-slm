"""Tool schemas and mock implementations. Real services can replace these later."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from config import QUERY_DB
from data.generate_query_data import generate as generate_query_data
from router.mock_agent import handle_message

logger = logging.getLogger("router.transactions")

QuestionType = Literal["seats", "revenue", "usage_rows"]
Segment = Literal["low", "mid", "high"]


class QueryDataInput(BaseModel):
    question_type: QuestionType
    filters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("filters")
    @classmethod
    def _filters_are_plain(cls, value: dict[str, Any]) -> dict[str, Any]:
        allowed = {"tier", "region", "month", "start_month", "end_month"}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown filters: {sorted(unknown)}")
        return value


class ForecastInput(BaseModel):
    segment: Segment
    horizon_quarters: int = Field(default=4, ge=1, le=8)


class SimulateInput(BaseModel):
    segment: Segment
    price_change_pct: float
    horizon_quarters: int = Field(default=4, ge=1, le=8)


class TransactionInput(BaseModel):
    session_id: str
    message: str
    context: dict[str, Any] = Field(default_factory=dict)


def _ensure_query_db() -> Path:
    if not QUERY_DB.exists():
        generate_query_data(QUERY_DB)
    return QUERY_DB


def query_data(question_type: str, filters: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = QueryDataInput(question_type=question_type, filters=filters or {})
    db = _ensure_query_db()
    clauses = []
    params: list[Any] = []
    mapping = {
        "tier": "tier",
        "region": "region",
        "month": "month",
    }
    for key, column in mapping.items():
        if key in payload.filters and payload.filters[key] not in (None, ""):
            clauses.append(f"{column} = ?")
            params.append(str(payload.filters[key]).lower() if key != "month" else payload.filters[key])
    if payload.filters.get("start_month"):
        clauses.append("month >= ?")
        params.append(payload.filters["start_month"])
    if payload.filters.get("end_month"):
        clauses.append("month <= ?")
        params.append(payload.filters["end_month"])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    if payload.question_type == "usage_rows":
        rows = [dict(row) for row in conn.execute(f"SELECT * FROM usage_monthly {where} ORDER BY month, tier, region", params)]
        conn.close()
        return {"question_type": payload.question_type, "filters": payload.filters, "rows": rows, "row_count": len(rows)}
    metric = "seats" if payload.question_type == "seats" else "revenue"
    row = conn.execute(
        f"SELECT COALESCE(SUM({metric}), 0) AS value, COUNT(*) AS row_count FROM usage_monthly {where}",
        params,
    ).fetchone()
    conn.close()
    return {
        "question_type": payload.question_type,
        "filters": payload.filters,
        "value": row["value"],
        "row_count": row["row_count"],
        "source": "synthetic usage_monthly",
    }


def forecast_revenue(segment: str, horizon_quarters: int = 4) -> dict[str, Any]:
    payload = ForecastInput(segment=segment, horizon_quarters=horizon_quarters)
    base = {"low": 120_000.0, "mid": 280_000.0, "high": 410_000.0}[payload.segment]
    series = []
    for quarter in range(1, payload.horizon_quarters + 1):
        mid = round(base * (1.02 ** (quarter - 1)), 2)
        series.append(
            {
                "quarter": quarter,
                "low": round(mid * 0.92, 2),
                "base": mid,
                "high": round(mid * 1.08, 2),
            }
        )
    return {
        "mock": True,
        "label": "MOCK forecast. Replace with the real ML model later.",
        "segment": payload.segment,
        "horizon_quarters": payload.horizon_quarters,
        "series": series,
    }


def simulate_price_change(segment: str, price_change_pct: float, horizon_quarters: int = 4) -> dict[str, Any]:
    payload = SimulateInput(
        segment=segment,
        price_change_pct=price_change_pct,
        horizon_quarters=horizon_quarters,
    )
    baseline = forecast_revenue(payload.segment, payload.horizon_quarters)
    # Assumed elasticity: a 1% price increase reduces volume by 0.4%.
    volume_factor = 1.0 - (payload.price_change_pct / 100.0) * 0.4
    price_factor = 1.0 + (payload.price_change_pct / 100.0)
    scenario_series = []
    for point in baseline["series"]:
        scenario_base = round(point["base"] * price_factor * volume_factor, 2)
        scenario_series.append(
            {
                "quarter": point["quarter"],
                "baseline_low": point["low"],
                "baseline_base": point["base"],
                "baseline_high": point["high"],
                "scenario_low": round(scenario_base * 0.92, 2),
                "scenario_base": scenario_base,
                "scenario_high": round(scenario_base * 1.08, 2),
            }
        )
    return {
        "mock": True,
        "label": "MOCK what-if. Replace with the real ML model later.",
        "segment": payload.segment,
        "price_change_pct": payload.price_change_pct,
        "horizon_quarters": payload.horizon_quarters,
        "assumed_churn_effect": {
            "volume_change_pct_per_price_pct": -0.4,
            "note": "A 1% price increase is assumed to reduce volume by 0.4%.",
        },
        "series": scenario_series,
    }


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
    "Read historical seats or revenue from the local usage store. Use this for past data questions. Do not use it for forecasts or what-ifs.",
    {
        "question_type": {
            "type": "string",
            "enum": ["seats", "revenue", "usage_rows"],
            "description": "seats for seat counts, revenue for historical revenue, usage_rows for raw monthly rows.",
        },
        "filters": {
            "type": "object",
            "description": "Optional filters: tier (low|mid|high), region (west|east|north|south), month, start_month, end_month.",
            "properties": {
                "tier": {"type": "string"},
                "region": {"type": "string"},
                "month": {"type": "string"},
                "start_month": {"type": "string"},
                "end_month": {"type": "string"},
            },
        },
    },
    ["question_type"],
)

FORECAST_SCHEMA = _schema(
    "forecast_revenue",
    "Return a mock baseline revenue forecast with a low/base/high range. Use this for future revenue forecasts. Do not invent numbers yourself.",
    {
        "segment": {"type": "string", "enum": ["low", "mid", "high"], "description": "Pricing tier to forecast."},
        "horizon_quarters": {"type": "integer", "description": "How many future quarters to forecast. Defaults to 4 if the user does not say."},
    },
    ["segment"],
)

SIMULATE_SCHEMA = _schema(
    "simulate_price_change",
    "Return a mock baseline versus scenario after a price change, including ranges and the assumed churn effect. Use this for what-if price questions.",
    {
        "segment": {"type": "string", "enum": ["low", "mid", "high"], "description": "Pricing tier whose price would change."},
        "price_change_pct": {"type": "number", "description": "Price change in percent. A 5% increase is 5, not 0.05."},
        "horizon_quarters": {"type": "integer", "description": "How many future quarters to simulate. Defaults to 4 if the user does not say."},
    },
    ["segment", "price_change_pct"],
)

TRANSACTION_SCHEMA = _schema(
    "transaction_agent",
    "Hand the conversation to the platform agent for writes such as creating a quote. Pass the user's words through. Do not collect quote fields yourself.",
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
    "forecast_revenue": forecast_revenue,
    "simulate_price_change": simulate_price_change,
    "transaction_agent": transaction_agent,
}


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name not in IMPLEMENTATIONS:
        return {"error": f"Unknown tool {name}"}
    try:
        return IMPLEMENTATIONS[name](**arguments)
    except (ValidationError, TypeError, ValueError) as exc:
        return {"error": str(exc)}
