"""Manual test UI for the SLM router. Serves on UI_PORT, default 8501."""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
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
    ACTIVE_MODEL,
    BILLING_DB,
    COMPARE_ORDER,
    CRM_DB,
    CRM_MODEL_DIR,
    DEFAULT_TENANT_ID,
    DEFAULT_USER_ID,
    GPU_MEMORY_UTILIZATION,
    MODELS,
    SERVED_MODEL_NAME,
    UI_HOST,
    UI_PORT,
    UI_PUBLIC_HOST,
    VLLM_BASE_URL,
    VLLM_HOST,
    VLLM_PORT,
    get_model,
)
from router.mock_agent import reset_sessions
from router.router import OPERATIONS, cancel_quote, handle_user_message, reset_router_sessions
from router.semantic_tool import list_metrics
from router.crm import (
    create_account,
    create_quote,
    crm_counts,
    forecast_usage,
    list_accounts,
    quote_recommendations,
)
from ui.datastore import overview as datastore_overview
from ui.datastore import query_rows as datastore_rows
from ui.observe import OBSERVE_DB, record_chat_result, record_event, snapshot as observe_snapshot
from ui.observe import start_collector, stop_collector

STATIC_DIR = Path(__file__).resolve().parent / "static"

FLOWS = [
    {
        "id": "data",
        "name": "Historical usage",
        "tool": "query_data",
        "summary": "Past internet usage in GB for an account, type, or region. The model must call the data tool and must not invent numbers.",
        "suggestions": [
            "How much internet data did North Wellness use?",
            "Show recent daily usage rows for Fair Mart.",
            "List the healthcare accounts.",
        ],
    },
    {
        "id": "forecast",
        "name": "Usage forecast",
        "tool": "forecast_usage",
        "summary": "Predicted internet usage in GB and a low/medium/high band for next week, next month, or next 3 months.",
        "suggestions": [
            "Forecast North Wellness internet usage for next week.",
            "Predict Fair Mart usage for next month.",
            "Forecast Jade Networks usage for the next 3 months.",
        ],
    },
    {
        "id": "recommend",
        "name": "Recommendations",
        "tool": "recommend_products",
        "summary": "Product and subscription-plan suggestions for a named account, based on similar accounts and purchase patterns.",
        "suggestions": [
            "Recommend products for North Wellness.",
            "Which subscription plan should Fair Mart use?",
            "Suggest products and a plan for Jade Networks.",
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
        "summary": "Creating a quote hands the session to the quote agent. Pick an account, product, and quantity, then confirm. Type cancel or use Cancel quote to return to the main router.",
        "suggestions": [
            "Create a quote for North Wellness.",
            "P006",
            "2 units",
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
            "Create a quote for North Wellness.",
            "What was Acme's billable amount last month?",
            "P006",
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
        "id": "spike",
        "name": "Usage spikes",
        "tool": "find_usage_spikes",
        "summary": "Flags customer months whose billing usage is far above that customer's own recent median. Plain totals still go to get_metric.",
        "suggestions": [
            "Was there any unusual usage in the last 12 months?",
            "Did Acme have any usage spikes in the last 12 months?",
            "Were there any spikes in token usage over the last 12 months?",
        ],
    },
    {
        "id": "observability",
        "name": "Observability",
        "tool": "get_observability",
        "summary": "Questions about model health, queues, GPU, latency, recent turns, or saved evals go to the observability tool. The model must copy the returned numbers.",
        "suggestions": [
            "Is the model server healthy?",
            "Are any requests waiting in the queue?",
            "How much GPU memory is the model using?",
            "What is the current time to first token?",
            "Which flows have we used recently?",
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
    "summary": "The model chooses a tool and explains the returned values. The router executes every tool, injects the session tenant, and records live observability.",
    "layers": [
        {
            "name": "Clients",
            "items": [
                {"name": "Tester UI", "detail": f"port {UI_PORT}, including Observability"},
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
                {"name": "crm.sqlite", "detail": "accounts, usage, products, quotes"},
                {"name": "billing.duckdb", "detail": "usage events and metrics"},
                {"name": "Trained models", "detail": "forecast and recommenders"},
                {"name": "Quote agent", "detail": "writes a CRM quote after confirm"},
                {"name": "Observability collectors", "detail": "vLLM metrics, GPU, host, observe.sqlite"},
            ],
        },
    ],
    "integration_steps": [
        "The client sends a message, session id, and tenant id to the router.",
        "The router sends the system prompt, history, and tool schemas to the model.",
        "The model returns a tool call with a name and arguments, or a plain question.",
        "The router strips any tenant id from the model arguments and injects the session tenant.",
        "The router runs the tool in Python and appends the JSON result to the conversation.",
        "The model writes a short reply that copies the returned values.",
        "The client receives the reply, tool calls, and a step-by-step operation trace.",
    ],
    "rules": [
        "The model does not compute numbers or invent missing values.",
        "If a forecast or recommendation field is missing, the model asks one short question.",
        "Internet usage history comes from the CRM store. Billing answers come from governed metrics.",
        "If billing usage could mean units or dollars, the model asks which metric to use.",
        "Unknown metrics are declined and the closest available metrics are listed.",
        "Customer names such as Acme, ZeroCo, and UpgradeCo belong to a tenant. They are not tenant ids.",
        "A request for another tenant still reads only the session tenant.",
        "Quote writes stay with the quote agent until the user confirms, cancels, or changes topic.",
        "Questions about model health, queues, GPU, or latency come from the observability tool.",
        "Type cancel, or use Cancel quote, to leave a quote and return to the main router.",
    ],
    "session": [
        {"name": "Tenant", "detail": "Chosen in the tester. The metric tool always uses this tenant."},
        {"name": "Quote handoff", "detail": "After transaction_agent, later messages go to the quote agent."},
        {"name": "Topic switch", "detail": "A billing, forecast, or observability question during a quote is answered by the main router. The quote stays open."},
        {"name": "Cancel", "detail": "Cancel works at any quote stage and returns control to the main router."},
        {"name": "Trace", "detail": "Each turn explains the router steps in plain language. Raw JSON stays collapsed until you expand it."},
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


class AccountCreateRequest(BaseModel):
    name: str = Field(min_length=1)
    account_type: str
    region: str


class QuoteCreateRequest(BaseModel):
    account: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    plan_id: str | None = None
    quantity: int = Field(default=1, ge=1)


def live_infra_snapshot() -> dict[str, Any]:
    mem = _meminfo()
    disk = os.statvfs(str(ROOT))
    disk_total = disk.f_frsize * disk.f_blocks
    disk_free = disk.f_frsize * disk.f_bavail
    memory = {
        "total_bytes": mem.get("MemTotal"),
        "available_bytes": mem.get("MemAvailable"),
        "used_bytes": (mem.get("MemTotal") or 0) - (mem.get("MemAvailable") or 0) if mem.get("MemTotal") else None,
    }
    if memory["total_bytes"]:
        memory["used_pct"] = round(100 * memory["used_bytes"] / memory["total_bytes"], 1)
    return {
        "gpu": _gpu_snapshot(),
        "memory": memory,
        "disk": {
            "total_bytes": disk_total,
            "free_bytes": disk_free,
            "used_bytes": disk_total - disk_free,
            "used_pct": round(100 * (disk_total - disk_free) / disk_total, 1) if disk_total else 0,
        },
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_collector(live_infra_snapshot)
    yield
    stop_collector()


app = FastAPI(title="SLM router tester", lifespan=lifespan)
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


_DEPLOY_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}


def _bytes_label(num: int | None) -> str:
    if num is None:
        return "unavailable"
    value = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num} B"


def _dir_bytes(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        out = subprocess.check_output(["du", "-sb", str(path)], text=True, timeout=12)
        return int(out.split()[0])
    except Exception:
        if path.is_file():
            return path.stat().st_size
        return None


def _meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, rest = line.split(":", 1)
            values[key] = int(rest.strip().split()[0]) * 1024
    except Exception:
        pass
    return values


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


def _gpu_snapshot() -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        ).strip()
        name, total, used, free, driver, util = [part.strip() for part in out.split(",")]
        total_mib = int(float(total))
        used_mib = int(float(used))
        return {
            "name": name,
            "driver": driver,
            "memory_total_mib": total_mib,
            "memory_used_mib": used_mib,
            "memory_free_mib": int(float(free)),
            "memory_used_pct": round(100 * used_mib / total_mib, 1) if total_mib else 0,
            "utilization": float(util),
        }
    except Exception:
        return None


def _rss_bytes(match: str) -> int | None:
    try:
        out = subprocess.check_output(["ps", "-eo", "rss,cmd"], text=True, timeout=3)
    except Exception:
        return None
    total = 0
    found = False
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        rss, cmd = parts
        if match in cmd:
            total += int(rss) * 1024
            found = True
    return total if found else None


def deployment_snapshot() -> dict[str, Any]:
    now = time.time()
    cached = _DEPLOY_CACHE.get("payload")
    if cached and now - float(_DEPLOY_CACHE.get("at") or 0) < 15:
        return cached

    mem = _meminfo()
    disk = os.statvfs(str(ROOT))
    disk_total = disk.f_frsize * disk.f_blocks
    disk_free = disk.f_frsize * disk.f_bavail
    model = get_model()
    gpu = _gpu_snapshot()
    stores = [
        {"name": "crm.sqlite", "detail": "accounts, usage, products, quotes", "bytes": _dir_bytes(CRM_DB)},
        {"name": "billing.duckdb", "detail": "usage events and metrics", "bytes": _dir_bytes(BILLING_DB)},
        {"name": "crm_models", "detail": "forecast and recommenders", "bytes": _dir_bytes(CRM_MODEL_DIR)},
        {"name": "observe.sqlite", "detail": "router events and live samples", "bytes": _dir_bytes(OBSERVE_DB)},
    ]
    weights = []
    for name in COMPARE_ORDER:
        entry = MODELS[name]
        path = Path(entry["local_dir"])
        weights.append(
            {
                "name": name,
                "display_name": entry["display_name"],
                "bytes": _dir_bytes(path),
                "active": name == ACTIVE_MODEL,
            }
        )
    payload = {
        "host": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": {
            "model": _cpu_model(),
            "count": os.cpu_count() or 0,
        },
        "memory": {
            "total_bytes": mem.get("MemTotal"),
            "available_bytes": mem.get("MemAvailable"),
            "used_bytes": (mem.get("MemTotal") or 0) - (mem.get("MemAvailable") or 0) if mem.get("MemTotal") else None,
        },
        "disk": {
            "total_bytes": disk_total,
            "free_bytes": disk_free,
            "used_bytes": disk_total - disk_free,
        },
        "gpu": gpu,
        "services": [
            {
                "name": "vLLM",
                "bind": f"{VLLM_HOST}:{VLLM_PORT}",
                "detail": f"OpenAI API, served as {SERVED_MODEL_NAME}",
                "rss_bytes": (_rss_bytes("vllm serve") or 0) + (_rss_bytes("VLLM::EngineCore") or 0) or None,
            },
            {
                "name": "Tester UI",
                "bind": f"{UI_HOST}:{UI_PORT}",
                "detail": "FastAPI portal, router, and tools",
                "rss_bytes": _rss_bytes("uvicorn ui.app:app"),
            },
        ],
        "model": {
            "registry_name": ACTIVE_MODEL,
            "display_name": model["display_name"],
            "hf_id": model["hf_id"],
            "served_name": SERVED_MODEL_NAME,
            "max_model_len": model.get("max_model_len"),
            "quantization": model.get("quantization") or "none",
            "gpu_memory_utilization": model.get("gpu_memory_utilization") or GPU_MEMORY_UTILIZATION,
        },
        "venvs": [
            {"name": ".venv", "detail": "router, UI, and vLLM", "bytes": _dir_bytes(ROOT / ".venv")},
            {"name": ".venv-dbt", "detail": "dbt and MetricFlow", "bytes": _dir_bytes(ROOT / ".venv-dbt")},
        ],
        "weights": weights,
        "stores": stores,
        "urls": _access_urls(),
    }
    for group in (payload["stores"], payload["weights"], payload["venvs"]):
        for item in group:
            item["size"] = _bytes_label(item.get("bytes"))
    if payload["memory"]["total_bytes"]:
        payload["memory"]["total"] = _bytes_label(payload["memory"]["total_bytes"])
        payload["memory"]["used"] = _bytes_label(payload["memory"]["used_bytes"])
        payload["memory"]["available"] = _bytes_label(payload["memory"]["available_bytes"])
        payload["memory"]["used_pct"] = round(
            100 * payload["memory"]["used_bytes"] / payload["memory"]["total_bytes"], 1
        )
    payload["disk"]["total"] = _bytes_label(disk_total)
    payload["disk"]["used"] = _bytes_label(disk_total - disk_free)
    payload["disk"]["free"] = _bytes_label(disk_free)
    payload["disk"]["used_pct"] = round(100 * (disk_total - disk_free) / disk_total, 1) if disk_total else 0
    for service in payload["services"]:
        service["rss"] = _bytes_label(service.get("rss_bytes"))
    _DEPLOY_CACHE["at"] = now
    _DEPLOY_CACHE["payload"] = payload
    return payload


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
        "deployment": deployment_snapshot(),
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
        latency_ms = round((time.perf_counter() - started) * 1000)
        record_chat_result(
            kind="chat",
            message=message,
            session_id=payload.session_id,
            tenant_id=payload.tenant_id,
            result=None,
            latency_ms=latency_ms,
            error=str(exc),
        )
        raise HTTPException(status_code=502, detail=f"Router request failed: {exc}") from exc
    result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    result["session_id"] = payload.session_id
    result["tenant_id"] = payload.tenant_id
    record_chat_result(
        kind="chat",
        message=message,
        session_id=payload.session_id,
        tenant_id=payload.tenant_id,
        result=result,
        latency_ms=result["latency_ms"],
    )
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
        latency_ms = round((time.perf_counter() - started) * 1000)
        record_chat_result(
            kind="cancel",
            message="cancel",
            session_id=payload.session_id,
            tenant_id=payload.tenant_id,
            result=None,
            latency_ms=latency_ms,
            error=str(exc),
        )
        raise HTTPException(status_code=502, detail=f"Cancel failed: {exc}") from exc
    result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    result["session_id"] = payload.session_id
    result["tenant_id"] = payload.tenant_id
    record_chat_result(
        kind="cancel",
        message="cancel",
        session_id=payload.session_id,
        tenant_id=payload.tenant_id,
        result=result,
        latency_ms=result["latency_ms"],
    )
    return result


@app.get("/api/accounts")
def accounts(account_type: str | None = None) -> dict[str, Any]:
    try:
        rows = list_accounts(account_type)
        return {"accounts": rows, "count": len(rows), "counts": crm_counts()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Account list failed: {exc}") from exc


@app.post("/api/accounts")
def accounts_create(payload: AccountCreateRequest) -> dict[str, Any]:
    try:
        account = create_account(payload.name, payload.account_type, payload.region)
    except ValueError as exc:
        record_event(kind="account", message=payload.name, ok=False, flow="account", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        record_event(kind="account", message=payload.name, ok=False, flow="account", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Create account failed: {exc}") from exc
    record_event(
        kind="account",
        message=payload.name,
        reply=account.get("account_id"),
        ok=True,
        flow="account",
    )
    return {"account": account}


@app.get("/api/accounts/{account_id}/recommendations")
def account_recommendations(account_id: str) -> dict[str, Any]:
    try:
        return quote_recommendations(account_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendations failed: {exc}") from exc


@app.get("/api/accounts/{account_id}/forecast")
def account_forecast(account_id: str, horizon: str = "next_month") -> dict[str, Any]:
    try:
        return forecast_usage(account_id, horizon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {exc}") from exc


@app.post("/api/quotes")
def quotes_create(payload: QuoteCreateRequest) -> dict[str, Any]:
    try:
        quote = create_quote(payload.account, payload.product_id, payload.plan_id, payload.quantity)
    except ValueError as exc:
        record_event(kind="quote", message=payload.account, ok=False, flow="quote", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        record_event(kind="quote", message=payload.account, ok=False, flow="quote", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Create quote failed: {exc}") from exc
    record_event(
        kind="quote",
        message=payload.account,
        reply=quote.get("quote_id"),
        ok=True,
        flow="quote",
    )
    return {"quote": quote}


@app.get("/api/observe")
def observe() -> dict[str, Any]:
    try:
        infra = deployment_snapshot()
        live = live_infra_snapshot()
        infra["gpu"] = live.get("gpu") or infra.get("gpu")
        if live.get("memory"):
            infra["memory"] = {**(infra.get("memory") or {}), **live["memory"]}
        if live.get("disk"):
            infra["disk"] = {**(infra.get("disk") or {}), **live["disk"]}
        return observe_snapshot(infra)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Observe snapshot failed: {exc}") from exc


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
    account_id: str | None = None,
    account_type: str | None = None,
    product_type: str | None = None,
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
        "account_id": account_id,
        "account_type": account_type,
        "product_type": product_type,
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
