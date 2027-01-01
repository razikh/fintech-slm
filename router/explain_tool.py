"""explain_change: why did a governed metric move between two periods?

The model picks the metric, period and dimension. All numbers come from
get_metric, and all arithmetic happens here, never in the model.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from router.semantic_tool import get_metric, resolve_time_range

# Only additive metrics: their group rows sum to the total.
METRICS = ("billable_amount", "billable_units")
DIMENSIONS = ("customer", "agent", "event_type", "plan")

EXPLAIN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "explain_change",
        "description": (
            "Explain why billed dollars or units went up or down between two periods, "
            "ranked by what drove the change. Use for 'why' questions and period comparisons."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "enum": list(METRICS), "description": "billable_units for usage; billable_amount for bills or dollars."},
                "current_period": {
                    "type": "string",
                    "description": "last_month, last_quarter, this_quarter, YYYY-MM, or 'YYYY-MM-DD to YYYY-MM-DD'.",
                },
                "previous_period": {
                    "type": "string",
                    "description": "Optional. Defaults to the period just before current_period. Must end before current_period starts.",
                },
                "break_down_by": {"type": "string", "enum": list(DIMENSIONS)},
                "filters": {"type": "object", "description": "Optional: customer, agent, plan, event_type."},
            },
            "required": ["metric", "current_period", "break_down_by"],
        },
    },
}


def _previous(start: date, end: date) -> dict[str, str]:
    """Whole calendar months compare with whole months; otherwise equal day counts."""
    prev_end = start - timedelta(days=1)
    if start.day == 1 and (end + timedelta(days=1)).day == 1:
        months = (end.year - start.year) * 12 + end.month - start.month + 1
        index = start.year * 12 + start.month - 1 - months
        prev_start = date(index // 12, index % 12 + 1, 1)
    else:
        prev_start = prev_end - (end - start)
    return {"start": prev_start.isoformat(), "end": prev_end.isoformat()}


def explain_change(
    metric: str,
    current_period: str | dict[str, str],
    break_down_by: str,
    previous_period: str | dict[str, str] | None = None,
    filters: dict[str, Any] | None = None,
    top_n: int = 5,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    # Small models sometimes send loose arguments. Accept the obvious forms.
    metric = {"usage": "billable_units", "units": "billable_units"}.get(metric, metric)
    if filters in ("", "{}"):
        filters = None
    if isinstance(filters, str):
        key, sep, value = filters.partition(":")
        if not sep:
            return {"error": "filters must look like {'customer': 'Acme'}"}
        filters = {key.strip(): value.strip()}
    if filters and break_down_by in filters:
        # Splitting one customer by customer explains nothing.
        break_down_by = "event_type"
    if metric not in METRICS:
        return {"error": f"metric must be one of {list(METRICS)}"}
    if break_down_by not in DIMENSIONS:
        return {"error": f"break_down_by must be one of {list(DIMENSIONS)}"}
    try:
        current = resolve_time_range(current_period)
        previous = (
            resolve_time_range(previous_period)
            if previous_period
            else _previous(date.fromisoformat(current["start"]), date.fromisoformat(current["end"]))
        )
    except ValueError as exc:
        return {"error": str(exc)}
    if previous["end"] >= current["start"]:
        return {"error": "previous_period must end before current_period starts."}

    totals: list[dict[str, float]] = []
    definition = ""
    for period in (current, previous):
        result = get_metric(
            metric=metric,
            time_range={"start": period["start"], "end": period["end"]},
            group_by=[break_down_by],
            filters=filters,
            limit=1000,
            tenant_id=tenant_id,
        )
        if "error" in result:
            return result
        if result["row_count"] >= 1000:
            return {"error": "Too many groups to compare safely. Add a filter."}
        definition = result["definition"]
        totals.append({row[break_down_by]: float(row["value"]) for row in result["rows"]})

    now, before = totals
    total_now, total_before = sum(now.values()), sum(before.values())
    delta = total_now - total_before
    drivers = []
    for name in set(now) | set(before):
        change = now.get(name, 0.0) - before.get(name, 0.0)
        drivers.append(
            {
                break_down_by: name,
                "previous": round(before.get(name, 0.0), 2),
                "current": round(now.get(name, 0.0), 2),
                "change": round(change, 2),
                "share_of_total_change_pct": round(change / delta * 100, 1) if delta else None,
            }
        )
    drivers.sort(key=lambda row: (-abs(row["change"]), row[break_down_by]))
    return {
        "metric": metric,
        "definition": definition,
        "current_period": {"start": current["start"], "end": current["end"]},
        "previous_period": {"start": previous["start"], "end": previous["end"]},
        "total_current": round(total_now, 2),
        "total_previous": round(total_before, 2),
        "total_change": round(delta, 2),
        "total_change_pct": round(delta / total_before * 100, 1) if total_before else None,
        "drivers": drivers[:top_n],
        "other_drivers": max(len(drivers) - top_n, 0),
        "tenant_id": tenant_id,
    }
