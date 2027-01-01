"""Scripted showcase of governed metric answers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.panel import Panel

from router.router import handle_user_message, reset_router_sessions
from router.mock_agent import reset_sessions

QUESTIONS = [
    {"tenant_id": "tenant_a", "text": "What was Acme's billable amount last quarter, by month?"},
    {"tenant_id": "tenant_a", "text": "How many active agents did we have last month?"},
    {"tenant_id": "tenant_a", "text": "How much did Acme use?"},
    {"tenant_id": "tenant_a", "text": "What is our customer satisfaction score?"},
    {"tenant_id": "tenant_a", "text": "Show billable amount for BetaOnly last month."},
    {"tenant_id": "tenant_a", "text": "What was ZeroCo's billable amount in March 2026?"},
    {"tenant_id": "tenant_a", "text": "How did UpgradeCo's billable amount change this quarter versus last quarter?"},
]


def main() -> None:
    console = Console()
    reset_router_sessions()
    reset_sessions()
    for index, item in enumerate(QUESTIONS, start=1):
        result = handle_user_message(
            item["text"],
            session_id=f"demo-{index}",
            tenant_id=item["tenant_id"],
        )
        console.print(Panel(item["text"], title=f"Question {index} tenant={item['tenant_id']}"))
        calls = result.get("tool_calls") or []
        if not calls:
            console.print("[yellow]No tool call. The router asked or declined.[/yellow]")
        for call in calls:
            console.print(f"Tool call: {call['name']} {json.dumps(call.get('arguments', {}), default=str)}")
            payload = call.get("result") or {}
            if payload.get("definition"):
                console.print(f"Definition: {payload['definition']}")
            console.print(json.dumps(payload, indent=2, default=str))
        console.print(Panel(result.get("reply") or "", title="Final answer"))
        console.print()


if __name__ == "__main__":
    main()
