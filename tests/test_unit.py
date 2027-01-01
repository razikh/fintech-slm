"""Unit tests that do not need a live model."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from data.generate_crm import generate as generate_crm
from data.generate_usage import generate as generate_usage
from data.train_crm_models import train as train_crm_models
from router.crm import create_account, forecast_usage, recommend_products, recommend_subscription_plan
from router.explain_tool import forecast_revenue, query_data, simulate_price_change, transaction_agent,explain_change
from router.mock_agent import handle_message, reset_sessions
from router.router import _tenant_customers, cancel_quote, reset_router_sessions
from router.semantic_tool import compare_metric, get_metric, list_metrics, resolve_time_range
from router.tools import forecast_revenue, query_data, simulate_price_change, transaction_agent
from router.router import (
    _tenant_customers,
    cancel_quote,
    compact_finished_tool_messages,
    compact_tool_result,
    fit_messages,
    reset_router_sessions,
    tool_schemas,
    trim_messages,
)
from router.semantic_tool import get_metric, list_metrics, resolve_time_range
from router.tools import get_observability, query_data, transaction_agent


def setup_module() -> None:
    generate_crm()
    train_crm_models()
    billing = Path("data/billing.duckdb")
    if not billing.exists():
        generate_usage()
    reset_sessions()


def test_query_data_shape() -> None:
    result = query_data("usage_gb", {"account_name": "North Wellness"})
    assert result["value"] > 0
    assert result["unit"] == "GB"
    assert result["row_count"] > 0


def test_usage_rows_are_capped_for_the_model_context() -> None:
    result = query_data("usage_rows", {})
    assert result["row_count"] > 12
    assert len(result["rows"]) <= 12
    assert result["truncated"] is True


def test_compact_tool_result_and_trim_messages() -> None:
    compact = compact_tool_result({"rows": [{"n": i} for i in range(30)], "row_count": 30})
    assert len(compact["rows"]) == 12
    assert compact["truncated"] is True
    messages = [{"role": "system", "content": "sys"}]
    for index in range(20):
        messages.append({"role": "user", "content": f"u{index}"})
        messages.append({"role": "assistant", "content": f"a{index}"})
    trimmed = trim_messages(messages, keep=6)
    assert trimmed[0]["role"] == "system"
    assert len(trimmed) == 7
    assert trimmed[-1]["content"] == "a19"


def test_finished_tool_history_is_compacted() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usage rows"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"rows": [' + ('{"n": 1},' * 40) + '{"n": 2}]}'},
        {"role": "assistant", "content": "Here are the rows."},
        {"role": "user", "content": "how is my infra usage looking?"},
    ]
    compacted = compact_finished_tool_messages(messages)
    assert compacted[3]["content"] != messages[3]["content"]
    assert "truncated" in compacted[3]["content"]
    fitted = fit_messages(messages, tools=tool_schemas())
    assert fitted[0]["role"] == "system"
    assert fitted[-1]["content"] == "how is my infra usage looking?"


def test_forecast_usage_shape() -> None:
    result = forecast_usage("North Wellness", "next_week")
    assert result["predicted_usage_gb"] > 0
    assert result["usage_band"] in {"low", "medium", "high"}
    assert result["horizon"] == "next_week"


def test_product_and_plan_recommendations() -> None:
    products = recommend_products("Fair Mart", limit=3)
    plans = recommend_subscription_plan("Fair Mart", limit=2)
    assert products["recommendations"]
    assert products["recommendations"][0]["product_type"] == "retail"
    assert products["similar_accounts"]
    assert products["similar_accounts"][0]["name"]
    assert "similarity" in products["similar_accounts"][0]
    assert products["recommendations"][0]["used_by_count"] >= 0
    assert plans["recommendations"]
    assert plans["recommendations"][0]["account_type"] == "retail"
    assert plans["similar_accounts"]
    assert plans["recommendations"][0]["used_by_count"] >= 1


def test_new_account_can_get_recommendations() -> None:
    account = create_account("Cedar Demo Market", "retail", "west")
    products = recommend_products(account["account_id"], limit=3)
    plans = recommend_subscription_plan(account["account_id"], limit=1)
    forecast = forecast_usage(account["account_id"], "next_month")
    assert products["recommendations"]
    assert plans["recommendations"]
    assert forecast["predicted_usage_gb"] > 0


def test_tool_schemas_include_crm_models() -> None:
    names = {item["function"]["name"] for item in tool_schemas()}
    assert {"query_data", "forecast_usage", "recommend_products", "recommend_subscription_plan", "get_observability"} <= names
    assert "forecast_revenue" not in names
    assert "simulate_price_change" not in names
    from config import ENABLE_SPIKE_TOOL
    if ENABLE_SPIKE_TOOL:
        assert "find_usage_spikes" in names
    else:
        assert "find_usage_spikes" not in names


def test_mock_agent_quote_flow() -> None:
    reset_sessions()
    first = transaction_agent("s1", "Create a quote for North Wellness.", {})
    assert first["status"] == "needs_input"
    second = handle_message("s1", "P006")
    assert second["status"] == "needs_input"
    third = handle_message("s1", "2 units")
    assert third["status"] == "awaiting_confirmation"
    fourth = handle_message("s1", "yes")
    assert fourth["status"] == "done"
    assert str(fourth["quote_id"]).startswith("Q-")


def test_mock_agent_cancel_before_confirmation() -> None:
    reset_sessions()
    first = transaction_agent("s-cancel", "Create a quote for Fair Mart.", {})
    assert first["status"] == "needs_input"
    cancelled = handle_message("s-cancel", "cancel")
    assert cancelled["status"] == "cancelled"
    restarted = handle_message("s-cancel", "Create a quote for Jade Networks.")
    assert restarted["status"] == "needs_input"


def test_tenant_a_customers_include_acme() -> None:
    customers = _tenant_customers("tenant_a")
    assert "Acme" in customers
    assert "ZeroCo" in customers
    assert "UpgradeCo" in customers
    assert "BetaOnly" not in customers


def test_cancel_quote_when_idle() -> None:
    reset_router_sessions()
    reset_sessions()
    result = cancel_quote("idle-session", tenant_id="tenant_a")
    assert result["agent_active"] is False
    assert "No quote is in progress" in result["reply"]
    assert result["operations"][0]["step"] == "session"


def test_cancel_quote_returns_to_router() -> None:
    from router.router import get_session

    reset_router_sessions()
    reset_sessions()
    session = get_session("quote-session", tenant_id="tenant_a")
    session.agent_active = True
    first = transaction_agent("quote-session", "Create a quote for North Wellness.", {})
    assert first["status"] == "needs_input"
    result = cancel_quote("quote-session", tenant_id="tenant_a")
    assert result["agent_active"] is False
    assert result["agent_status"] == "cancelled"
    assert "cancelled" in result["reply"].lower()
    assert any(item.get("name") == "transaction_agent" for item in result["operations"])


def test_observability_tool_topics() -> None:
    overview = get_observability("all")
    assert overview["topic"] == "all"
    assert "serving" in overview
    assert "queues" in overview
    assert "gpu" in overview
    assert "host" in overview
    assert "recent" not in overview
    assert len(str(overview)) < 1800
    queues = get_observability("queues")
    assert "requests_waiting" in queues["queues"]
    bad = get_observability("not-a-topic")
    assert "error" in bad
    assert "queues" in bad["topics"]


def test_list_metrics_catalog() -> None:
    catalog = list_metrics()
    names = {item["name"] for item in catalog["metrics"]}
    assert {"billable_units", "billable_amount", "active_agents", "avg_amount_per_agent"} <= names


def test_unknown_metric_rejected() -> None:
    result = get_metric("customer_satisfaction", "last_month", tenant_id="tenant_a")
    assert result["error"] == "unknown_metric"
    assert "billable_amount" in result["valid_metrics"]


def test_time_range_last_month() -> None:
    resolved = resolve_time_range("last_month")
    assert resolved["start"] <= resolved["end"]


def test_zero_usage_month() -> None:
    result = get_metric(
        "billable_amount",
        {"start": "2026-03-01", "end": "2026-03-31"},
        filters={"customer": "ZeroCo"},
        tenant_id="tenant_a",
    )
    assert "error" not in result
    values = [row.get("value") or 0 for row in result["rows"]]
    assert sum(values) == 0


def test_tenant_isolation() -> None:
    other = get_metric(
        "billable_amount",
        "last_month",
        filters={"customer": "BetaOnly"},
        tenant_id="tenant_a",
    )
    own = get_metric(
        "billable_amount",
        "last_month",
        filters={"customer": "BetaOnly"},
        tenant_id="tenant_b",
    )
    other_total = sum((row.get("value") or 0) for row in other["rows"])
    own_total = sum((row.get("value") or 0) for row in own["rows"])
    assert other_total == 0
    assert own_total > 0


def test_upgrade_price_changes() -> None:
    june = get_metric(
        "billable_amount",
        {"start": "2026-06-01", "end": "2026-06-30"},
        filters={"customer": "UpgradeCo"},
        tenant_id="tenant_a",
    )
    july = get_metric(
        "billable_amount",
        {"start": "2026-07-01", "end": "2026-07-31"},
        filters={"customer": "UpgradeCo"},
        tenant_id="tenant_a",
    )
    assert june["rows"]
    assert july["rows"]
    assert june["definition"]


def test_time_range_this_quarter() -> None:
    resolved = resolve_time_range("this_quarter", latest=date(2026, 11, 15))
    assert (resolved["start"], resolved["end"]) == ("2026-10-01", "2026-11-15")


def test_compare_metric_this_quarter_versus_last() -> None:
    result = compare_metric(
        "billable_amount", "this_quarter", "last_quarter", filters={"customer": "UpgradeCo"}, tenant_id="tenant_a"
    )
    assert result["current"]["time_range"] == {"start": "2026-10-01", "end": "2026-12-31"}
    assert result["previous"]["time_range"] == {"start": "2026-07-01", "end": "2026-09-30"}


def test_overlapping_periods_are_rejected() -> None:
    compared = compare_metric("billable_amount", "last_quarter", "last_12_months", tenant_id="tenant_a")
    assert compared["error"] == "invalid_periods"
    explained = explain_change("billable_amount", "last_quarter", "customer", "last_12_months", tenant_id="tenant_a")
    assert "must end before" in explained["error"]


def test_compare_metric_quarter_over_quarter() -> None:
    result = compare_metric(
        "billable_amount",
        current_range={"start": "2026-07-01", "end": "2026-07-31"},
        previous_range={"start": "2026-06-01", "end": "2026-06-30"},
        filters={"customer": "UpgradeCo"},
        tenant_id="tenant_a",
    )
    assert "error" not in result
    assert result["current"]["value"] > 0
    assert result["previous"]["value"] > 0
    assert result["change_pct"] is not None


def test_compare_metric_rejects_other_tenant_data() -> None:
    result = compare_metric(
        "billable_amount",
        current_range="last_month",
        previous_range="last_quarter",
        filters={"customer": "BetaOnly"},
        tenant_id="tenant_a",
    )
    assert "error" not in result
    assert result["current"]["value"] == 0
    assert result["previous"]["value"] == 0
    Path("data/billing.duckdb").exists()
