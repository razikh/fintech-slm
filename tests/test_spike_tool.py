"""Unit tests for find_usage_spikes. No live model needed."""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest

from config import BILLING_DB
from data.generate_usage import generate as generate_usage
from router import router as router_module
from router.semantic_tool import ground_truth_sql
from router.spike_tool import SPIKE_SCHEMA, TOOL_NAME, find_spikes, find_usage_spikes

TENANT_A_CUSTOMERS = {
    "Acme", "Globex", "Hooli", "Initech", "Soylent", "Stark", "Umbrella", "UpgradeCo", "Wayne", "ZeroCo",
}


def setup_module() -> None:
    if not Path(BILLING_DB).exists():
        generate_usage(Path(BILLING_DB))


def _months(result: dict) -> set[str]:
    return {spike["month"] for spike in result["spikes"]}


def test_planted_june_spike_flagged_for_every_tenant_a_customer() -> None:
    result = find_spikes("tenant_a", "last_12_months")
    assert "error" not in result
    assert _months(result) == {"2026-06"}
    assert {spike["customer"] for spike in result["spikes"]} == TENANT_A_CUSTOMERS
    assert result["spike_count"] == 10
    assert all(spike["ratio"] >= result["threshold"] for spike in result["spikes"])


def test_large_but_steady_tenant_is_not_a_spike() -> None:
    # tenant_c is 4x bigger than the others all year. Big is not unusual.
    result = find_spikes("tenant_c", "last_12_months")
    assert result["customers_checked"] == 10
    assert result["spike_count"] == 0


def test_empty_month_does_not_create_false_spikes() -> None:
    # ZeroCo has no usage in March. April and May must not be flagged because of it.
    result = find_spikes("tenant_a", "last_12_months", customer="ZeroCo")
    assert _months(result) == {"2026-06"}


def test_months_after_spike_are_not_distorted() -> None:
    result = find_spikes("tenant_a", "last_quarter")
    assert result["time_range"]["start"] == "2026-07-01"
    assert result["months_checked"] == ["2026-07", "2026-08", "2026-09"]
    assert result["spike_count"] == 0


def test_history_from_before_the_period_is_used() -> None:
    # Only June is requested, but its baseline comes from March to May.
    result = find_spikes("tenant_a", "2026-06")
    assert result["months_checked"] == ["2026-06"]
    assert result["spike_count"] == 10


def test_first_months_reported_as_not_enough_history() -> None:
    result = find_spikes("tenant_a", "last_12_months")
    assert result["months_without_enough_history"] == ["2026-01", "2026-02"]
    assert "2026-01" not in result["months_checked"]


def test_values_match_hand_written_sql() -> None:
    result = find_spikes("tenant_a", "2026-06", customer="Acme")
    [spike] = result["spikes"]

    def month_total(start: str, end: str) -> float:
        rows = ground_truth_sql("billable_amount", "tenant_a", start, end, {"customer": "Acme"})
        return sum(row.get("value") or 0 for row in rows)

    june = month_total("2026-06-01", "2026-06-30")
    history = [
        month_total("2026-03-01", "2026-03-31"),
        month_total("2026-04-01", "2026-04-30"),
        month_total("2026-05-01", "2026-05-31"),
    ]
    baseline = statistics.median(history)
    assert spike["value"] == round(june, 2)
    assert spike["baseline"] == round(baseline, 2)
    assert spike["ratio"] == round(june / baseline, 2)


def test_event_type_filter_and_units_measure() -> None:
    result = find_spikes("tenant_a", "last_12_months", event_type="llm_tokens", measure="billable_units")
    assert _months(result) == {"2026-06"}
    assert all(isinstance(spike["value"], int) for spike in result["spikes"])
    assert result["filters"] == {"event_type": "llm_tokens"}


def test_customer_match_ignores_case() -> None:
    result = find_spikes("tenant_a", "last_12_months", customer="acme")
    assert [spike["customer"] for spike in result["spikes"]] == ["Acme"]


def test_other_tenant_customer_returns_nothing() -> None:
    result = find_spikes("tenant_a", "last_12_months", customer="BetaOnly")
    assert result["customers_checked"] == 0
    assert result["spikes"] == []
    assert "No usage found" in result["note"]


def test_model_supplied_tenant_is_ignored() -> None:
    result = find_usage_spikes({"time_range": "last_12_months", "tenant_id": "tenant_c"}, tenant_id="tenant_a")
    assert result["tenant_id"] == "tenant_a"
    assert result["spike_count"] == 10


def test_model_cannot_choose_threshold() -> None:
    result = find_usage_spikes({"time_range": "last_12_months", "threshold": 1.1}, tenant_id="tenant_a")
    assert "error" in result


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"time_range": "next_year"},
        {"time_range": "last_12_months", "event_type": "emails"},
        {"time_range": "last_12_months", "measure": "revenue"},
    ],
)
def test_bad_arguments_return_errors(arguments: dict) -> None:
    assert "error" in find_usage_spikes(arguments, tenant_id="tenant_a")


def test_missing_session_tenant_is_an_error() -> None:
    assert "error" in find_usage_spikes({"time_range": "last_12_months"}, tenant_id=None)


def test_schema_hides_injected_and_fixed_settings() -> None:
    properties = SPIKE_SCHEMA["function"]["parameters"]["properties"]
    assert "tenant_id" not in properties
    assert "threshold" not in properties
    assert SPIKE_SCHEMA["function"]["parameters"]["required"] == ["time_range"]


def test_router_registers_tool_after_existing_tools() -> None:
    names = [schema["function"]["name"] for schema in router_module.tool_schemas()]
    assert names == [
        "query_data",
        "list_metrics",
        "get_metric",
        "compare_metric",
        "explain_change",
        "forecast_usage",
        "recommend_products",
        "recommend_subscription_plan",
        "transaction_agent",
        "get_observability",
        TOOL_NAME,
    ]
    assert TOOL_NAME in router_module.OPERATIONS
    assert TOOL_NAME in router_module.SYSTEM_PROMPT


def test_router_injects_session_tenant() -> None:
    session = router_module.SessionState("spike-session", tenant_id="tenant_a", user_id="cfo")
    result = router_module._execute_tool(
        session, TOOL_NAME, {"time_range": "last_12_months", "tenant_id": "tenant_c"}
    )
    assert result["tenant_id"] == "tenant_a"
    assert result["spike_count"] == 10


def test_disabled_flag_hides_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(router_module, "ENABLE_SPIKE_TOOL", False)
    names = [schema["function"]["name"] for schema in router_module.tool_schemas()]
    assert TOOL_NAME not in names
    session = router_module.SessionState("spike-off", tenant_id="tenant_a", user_id="cfo")
    assert "error" in router_module._execute_tool(session, TOOL_NAME, {"time_range": "last_12_months"})
