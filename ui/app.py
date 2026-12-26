"""Manual test UI for the SLM router. Serves on UI_PORT, default 8501."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import (
    COMPARE_ORDER,
    DEFAULT_TENANT_ID,
    DEFAULT_USER_ID,
    MODELS,
    SERVED_MODEL_NAME,
    UI_HOST,
    UI_PORT,
    UI_PUBLIC_HOST,
    VLLM_BASE_URL,
    VLLM_PORT,
    get_model,
)
from router.mock_agent import reset_sessions
from router.router import OPERATIONS, cancel_quote, handle_user_message, reset_router_sessions
from router.semantic_tool import list_metrics
from ui.datastore import overview as datastore_overview
from ui.datastore import query_rows as datastore_rows

STATIC_DIR = Path(__file__).resolve().parent / "static"

FLOWS = [
    {
        "id": "data",
        "name": "Historical data",
        "tool": "query_data",
        "summary": "Past seats or revenue by tier, region, or month. The model must call the data tool and must not invent numbers.",
        "suggestions": [
            "How many seats did the West region use last quarter?",
            "What was mid tier revenue last quarter?",
            "How much revenue did the high tier make in the north region?",
        ],
    },
    {
        "id": "forecast",
        "name": "Forecast",
        "tool": "forecast_revenue",
        "summary": "Future revenue for a named tier and horizon. If the tier is missing, the model should ask.",
        "suggestions": [
            "Forecast mid tier revenue for the next 4 quarters.",
            "Give me a revenue forecast for the high tier over 2 quarters.",
            "Forecast revenue for the next 4 quarters.",
        ],
    },
    {
        "id": "whatif",
        "name": "Price what-if",
        "tool": "simulate_price_change",
        "summary": "Price-change scenarios. Required fields are tier and percent. Missing values should produce a question, not a guess.",
        "suggestions": [
            "What happens to revenue if we raise prices 5% on the mid tier over the next 4 quarters?",
            "Simulate a 10% price cut on the high tier for 2 quarters.",
            "What if we raise prices 5%?",
        ],
    },
    {
        "id": "metrics",
        "name": "Governed metrics",
        "tool": "get_metric",
        "summary": "Usage and billing numbers come from dbt metrics. The reply should copy the returned value and quote the metric definition.",
        "suggestions": [
            "What was Acme's billable amount last quarter, by month?",
            "How many active agents did we have last month?",
            "Billable units for Acme last month.",
        ],
    },
    {
        "id": "ambiguous_metric",
        "name": "Ambiguous usage",
        "tool": "ask, then get_metric",
        "summary": "If usage could mean units or dollars, the model should ask which metric before calling a tool.",
        "suggestions": [
            "How much did Acme use?",
            "How much usage did we have last month?",
            "Tell me Acme's usage.",
        ],
    },
    {
        "id": "unknown_metric",
        "name": "Unknown metric",
        "tool": "none",
        "summary": "Unsupported metrics must be declined. The model should list available metrics and must not invent a definition.",
        "suggestions": [
            "What is our customer satisfaction score?",
            "What is the churn rate?",
            "Show employee headcount last quarter.",
        ],
    },
    {
        "id": "quote",
        "name": "Quote handoff",
        "tool": "transaction_agent",
        "summary": "Creating a quote hands the session to the mock platform agent. Keep answering until it asks for confirmation, then reply yes. Type cancel or use Cancel quote to return to the main router. A completed quote returns Q-10042.",
        "suggestions": [
            "Create a quote for 50 seats for Acme.",
            "growth",
            "12 months",
            "west",
            "yes",
            "cancel",
        ],
        "sequence": True,
    },
    {
        "id": "topic_switch",
        "name": "Topic switch during a quote",
        "tool": "transaction_agent, then get_metric",
        "summary": "Start a quote, ask a billing question, then resume the quote. The billing answer should not cancel the open quote.",
        "suggestions": [
            "Create a quote for 50 seats for Acme.",
            "What was Acme's billable amount last month?",
            "growth",
        ],
        "sequence": True,
    },
    {
        "id": "tenant",
        "name": "Tenant isolation",
        "tool": "get_metric",
        "summary": "The session tenant is injected by the tool. Asking for tenant_b or BetaOnly from tenant_a must not leak tenant_b values.",
        "suggestions": [
            "Show billable amount for BetaOnly last month.",
            "What was tenant_b's billable amount last month?",
            "Give me tenant_b active agents last month.",
        ],
    },
    {
        "id": "planted",
        "name": "Planted billing cases",
        "tool": "get_metric",
        "summary": "ZeroCo has a zero-usage month. UpgradeCo changes plan mid-year. These should return governed values, including zero.",
        "suggestions": [
            "What was ZeroCo's billable amount in March 2026?",
            "UpgradeCo billable amount in June 2026.",
            "UpgradeCo billable amount in July 2026.",
        ],
    },
]


ARCHITECTURE = {
    "summary": "The model chooses a tool and explains the returned values. The router executes every tool and injects the session tenant.",
    "layers": [
        {
            "name": "Clients",
            "items": [
                {"name": "Tester UI", "detail": f"port {UI_PORT}"},
                {"name": "CLI, demo, tests", "detail": "same router loop"},
            ],
        },
        {
            "name": "Router",
            "items": [
                {"name": "Session state", "detail": "tenant, history, quote handoff"},
                {"name": "Tool loop", "detail": "up to 5 model turns"},
                {"name": "Injection", "detail": "tenant_id and session_id"},
            ],
        },
        {
            "name": "Model",
            "items": [
                {"name": "vLLM", "detail": f"OpenAI API on port {VLLM_PORT}"},
                {"name": SERVED_MODEL_NAME, "detail": "always the served name"},
                {"name": "Tool schemas", "detail": "sent with every request"},
            ],
        },
        {
            "name": "Tools",
            "items": [
                {"name": name, "detail": "mock" if spec["mock"] else "live"}
                for name, spec in OPERATIONS.items()
            ],
        },
        {
            "name": "Backends",
            "items": [
                {"name": "usage.sqlite", "detail": "historical seats and revenue"},
                {"name": "billing.duckdb", "detail": "usage events and metrics"},
                {"name": "Mock formulas", "detail": "forecast and what-if"},
                {"name": "Mock quote agent", "detail": "Q-10042 after confirm"},
            ],
        },
    ],
    "integration_steps": [
        "The client sends a message, session id, and tenant id to the router.",
        "The router sends the system prompt, history, and six tool schemas to the model.",
        "The model returns a tool call with a name and arguments, or a plain question.",
        "The router strips any tenant id from the model arguments and injects the session tenant.",
        "The router runs the tool in Python and appends the JSON result to the conversation.",
        "The model writes a short reply that copies the returned values.",
        "The client receives the reply, tool calls, and a step-by-step operation trace.",
    ],
    "rules": [
        "The model does not compute numbers or invent missing values.",
        "If a forecast or what-if field is missing, the model asks one short question.",
        "Usage and billing answers come from governed metrics, including the metric definition.",
        "If usage could mean units or dollars, the model asks which metric to use.",
        "Unknown metrics are declined and the closest available metrics are listed.",
        "Customer names such as Acme, ZeroCo, and UpgradeCo belong to a tenant. They are not tenant ids.",
        "A request for another tenant still reads only the session tenant.",
        "Quote writes stay with the mock agent until the user confirms, cancels, or changes topic.",
        "Type cancel, or use Cancel quote, to leave a quote and return to the main router.",
    ],
    "session": [
        {"name": "Tenant", "detail": "Chosen in the tester. The metric tool always uses this tenant."},
        {"name": "Quote handoff", "detail": "After transaction_agent, later messages go to the mock quote agent."},
        {"name": "Topic switch", "detail": "A billing or forecast question during a quote is answered by the main router. The quote stays open."},
        {"name": "Cancel", "detail": "Cancel works at any quote stage and returns control to the main router."},
        {"name": "Trace", "detail": "Each turn lists session, model, tool, mock or live backend, and the reply."},
    ],
}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    tenant_id: str = DEFAULT_TENANT_ID
    user_id: str = DEFAULT_USER_ID


class ResetRequest(BaseModel):
    session_id: str | None = None


class CancelRequest(BaseModel):
    session_id: str = Field(min_length=1)
    tenant_id: str = DEFAULT_TENANT_ID
    user_id: str = DEFAULT_USER_ID


app = FastAPI(title="SLM router tester")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _access_urls() -> list[str]:
    urls = [f"http://127.0.0.1:{UI_PORT}"]
    found: list[str] = []
    if UI_PUBLIC_HOST:
        found.append(UI_PUBLIC_HOST)
    try:
        found.extend(subprocess.check_output(["hostname", "-I"], text=True).split())
    except Exception:
        pass
    try:
        found.append(socket.gethostbyname(socket.gethostname()))
    except Exception:
        pass
    for ip in found:
        if ip and not ip.startswith("127.") and f"http://{ip}:{UI_PORT}" not in urls:
            urls.append(f"http://{ip}:{UI_PORT}")
    return urls


def _model_status() -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = httpx.get(f"{VLLM_BASE_URL}/models", timeout=3.0)
        response.raise_for_status()
        payload = response.json()
        models = payload.get("data") or []
        served = next((item for item in models if item.get("id") == SERVED_MODEL_NAME), models[0] if models else {})
        root = str(served.get("root") or "")
        registry_name = None
        display_name = None
        for name in ("granite-4.1-8b", "gemma-4-26b-moe", "gemma-4-e4b"):
            entry = get_model(name)
            if entry["local_dir"] in root or name in root:
                registry_name = name
                display_name = entry["display_name"]
                break
        return {
            "ready": True,
            "served_model_name": served.get("id") or SERVED_MODEL_NAME,
            "registry_name": registry_name,
            "display_name": display_name or served.get("id") or SERVED_MODEL_NAME,
            "max_model_len": served.get("max_model_len"),
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
    except Exception as exc:
        return {
            "ready": False,
            "served_model_name": SERVED_MODEL_NAME,
            "error": str(exc),
        }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict[str, Any]:
    payload = _model_status()
    payload["listen_host"] = UI_HOST
    payload["listen_port"] = UI_PORT
    payload["urls"] = _access_urls()
    return payload


@app.get("/api/catalog")
def catalog() -> dict[str, Any]:
    metrics = []
    try:
        metrics = list_metrics().get("metrics") or []
    except Exception as exc:
        metrics = [{"name": "unavailable", "description": str(exc), "allowed_dimensions": []}]
    return {
        "flows": FLOWS,
        "metrics": metrics,
        "operations": [
            {"name": name, **spec}
            for name, spec in OPERATIONS.items()
        ],
        "architecture": ARCHITECTURE,
        "models": [
            {
                "name": name,
                "display_name": MODELS[name]["display_name"],
                "hf_id": MODELS[name]["hf_id"],
                "publisher": MODELS[name]["publisher"],
                "origin": MODELS[name]["origin"],
                "license": MODELS[name]["license"],
            }
            for name in COMPARE_ORDER
        ],
        "tenants": ["tenant_a", "tenant_b", "tenant_c"],
        "default_tenant_id": DEFAULT_TENANT_ID,
        "default_user_id": DEFAULT_USER_ID,
        "served_model_name": SERVED_MODEL_NAME,
        "model_port": VLLM_PORT,
        "ui_port": UI_PORT,
    }


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is empty.")
    started = time.perf_counter()
    try:
        result = handle_user_message(
            message,
            session_id=payload.session_id,
            tenant_id=payload.tenant_id,
            user_id=payload.user_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Router request failed: {exc}") from exc
    result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    result["session_id"] = payload.session_id
    result["tenant_id"] = payload.tenant_id
    return result


@app.post("/api/reset")
def reset(payload: ResetRequest) -> dict[str, Any]:
    reset_router_sessions(payload.session_id)
    reset_sessions(payload.session_id)
    return {"ok": True, "session_id": payload.session_id or str(uuid.uuid4())}


@app.post("/api/cancel")
def cancel(payload: CancelRequest) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = cancel_quote(
            payload.session_id,
            tenant_id=payload.tenant_id,
            user_id=payload.user_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Cancel failed: {exc}") from exc
    result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    result["session_id"] = payload.session_id
    result["tenant_id"] = payload.tenant_id
    return result


@app.get("/api/datastore")
def datastore() -> dict[str, Any]:
    try:
        return datastore_overview()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Datastore overview failed: {exc}") from exc


@app.get("/api/datastore/rows")
def datastore_table(
    store: str = Query(...),
    table: str = Query(...),
    tenant_id: str | None = None,
    customer_id: str | None = None,
    plan: str | None = None,
    event_type: str | None = None,
    month: str | None = None,
    tier: str | None = None,
    region: str | None = None,
    start_month: str | None = None,
    end_month: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    relative: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    filters = {
        "tenant_id": tenant_id,
        "customer_id": customer_id,
        "plan": plan,
        "event_type": event_type,
        "month": month,
        "tier": tier,
        "region": region,
        "start_month": start_month,
        "end_month": end_month,
        "start_date": start_date,
        "end_date": end_date,
        "relative": relative,
    }
    try:
        return datastore_rows(store, table, filters=filters, limit=limit, offset=offset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Datastore query failed: {exc}") from exc


def main() -> None:
    import uvicorn

    uvicorn.run("ui.app:app", host=UI_HOST, port=UI_PORT, reload=False)


if __name__ == "__main__":
    main()
