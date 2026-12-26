"""Routing loop, tool execution, and platform-agent handoff state."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import OpenAI

from config import (
    DEFAULT_CUSTOMER_ID,
    DEFAULT_TENANT_ID,
    DEFAULT_USER_ID,
    MAX_TOOL_ITERATIONS,
    OPENAI_API_KEY,
    REQUEST_TIMEOUT_S,
    ROUTER_MAX_TOKENS,
    ROUTER_TEMPERATURE,
    SERVED_MODEL_NAME,
    VLLM_BASE_URL,
    BILLING_DB,
)
from router.semantic_tool import get_metric, list_metrics, metric_tool_schemas
from router.tools import (
    FORECAST_SCHEMA,
    QUERY_DATA_SCHEMA,
    SIMULATE_SCHEMA,
    TRANSACTION_SCHEMA,
    call_tool,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("router")

SYSTEM_PROMPT = """You route requests for a business assistant. You do not compute numbers and you do not invent values.

Current session tenant: {tenant_id}
Customers in this tenant: {customers}

Rules:
- Never do math. Never invent missing values, discounts, dates, quantities, or defaults such as the mid tier.
- If a required field for a forecast or what-if tool is missing, ask one short question. Do not guess. Words like usual, typical, normal, or standard are missing values.
- For historical seats or revenue by tier or region, call query_data. Never answer those numbers from memory and never compute them.
- For usage, billing, or agent questions, call get_metric. Never answer those numbers from memory and never compute them.
- If a usage question could mean more than one metric, for example units versus dollars, ask which one before calling get_metric.
- If no metric matches, say that metric is not available and list the closest available ones. Never invent a definition. Headcount and satisfaction are not active_agents.
- Never write SQL.
- For forecasts, call forecast_revenue. For price what-ifs, call simulate_price_change.
- For transactions such as creating a quote, call transaction_agent with the user's words. Do not collect quote fields yourself. The agent asks follow-ups and asks for confirmation.
- After a tool returns, explain the result in plain business language. Copy every metric value exactly as returned, with no rounding. Include ranges when the tool returns ranges. For metrics, quote the metric definition text and the time period.
- Customer names such as Acme, ZeroCo, or UpgradeCo are customers, not tenants. If the customer is in the current tenant list, call get_metric. Do not refuse those questions as another tenant's data.
- The metric tool always reads only the current session tenant. Never pass a tenant id. If the user names another tenant or a customer that is not in this tenant, still call get_metric for this session tenant and then say you can only show this tenant's data.
- Keep answers short and concrete.
"""

OPERATIONS = {
    "query_data": {
        "kind": "datastore",
        "mock": False,
        "backend": "SQLite data/usage.sqlite, table usage_monthly",
        "detail": "Sums historical seats or revenue. This is a query, not a model.",
        "model_chooses": "question_type and optional tier, region, or month filters",
        "router_runs": "SQLite sum of seats or revenue",
    },
    "list_metrics": {
        "kind": "catalog",
        "mock": False,
        "backend": "dbt metric catalog",
        "detail": "Lists governed metric names and definitions.",
        "model_chooses": "whether the catalog is needed",
        "router_runs": "reads dbt metric names and definitions",
    },
    "get_metric": {
        "kind": "semantic",
        "mock": False,
        "backend": "dbt MetricFlow on data/billing.duckdb",
        "detail": "Runs the governed metric for the session tenant. The model does not write SQL.",
        "model_chooses": "metric, time range, group_by, and filters",
        "router_runs": "MetricFlow query with the session tenant injected",
    },
    "forecast_revenue": {
        "kind": "mock_model",
        "mock": True,
        "backend": "mock forecast formula in router/tools.py",
        "detail": "There is no trained forecasting model yet. The tool returns a fixed mock series.",
        "model_chooses": "tier and horizon in quarters",
        "router_runs": "mock low/base/high series",
    },
    "simulate_price_change": {
        "kind": "mock_model",
        "mock": True,
        "backend": "mock what-if formula in router/tools.py",
        "detail": "There is no trained what-if model yet. The tool applies a mock forecast and an assumed 0.4 volume change per 1% price change.",
        "model_chooses": "tier, price change percent, and horizon",
        "router_runs": "mock baseline versus scenario series",
    },
    "transaction_agent": {
        "kind": "mock_agent",
        "mock": True,
        "backend": "mock quote agent in router/mock_agent.py",
        "detail": "Collects quote fields and confirms the write. A completed quote returns Q-10042.",
        "model_chooses": "to hand the quote request to the platform agent",
        "router_runs": "mock quote session, confirmation, and cancel",
    },
}

CANCEL_PHRASES = {
    "cancel",
    "cancel quote",
    "stop",
    "stop quote",
    "exit",
    "exit quote",
    "back",
    "back to router",
    "abort",
    "never mind",
    "nevermind",
}

TOPIC_PROMPT = """You decide whether the latest user message is about the quote currently in progress.
Reply with exactly yes or no.
yes = the message continues the quote, answers a quote question, confirms, or cancels.
no = the user clearly changed topic, for example asking about revenue, usage, or a forecast.
"""


class SessionState:
    def __init__(self, session_id: str, tenant_id: str, user_id: str, customer_id: str = ""):
        self.session_id = session_id
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.customer_id = customer_id
        self.agent_active = False
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": _system_prompt(tenant_id)}]
        self.last_tool_calls: list[dict[str, Any]] = []
        self.last_operations: list[dict[str, Any]] = []


_SESSIONS: dict[str, SessionState] = {}


def reset_router_sessions(session_id: str | None = None) -> None:
    if session_id is None:
        _SESSIONS.clear()
    else:
        _SESSIONS.pop(session_id, None)


def get_session(
    session_id: str,
    tenant_id: str | None = None,
    user_id: str | None = None,
    customer_id: str | None = None,
) -> SessionState:
    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = SessionState(
            session_id=session_id,
            tenant_id=tenant_id or DEFAULT_TENANT_ID,
            user_id=user_id or DEFAULT_USER_ID,
            customer_id=customer_id or DEFAULT_CUSTOMER_ID,
        )
    session = _SESSIONS[session_id]
    if tenant_id and session.tenant_id != tenant_id:
        session.tenant_id = tenant_id
        session.messages[0] = {"role": "system", "content": _system_prompt(tenant_id)}
    if user_id:
        session.user_id = user_id
    if customer_id is not None:
        session.customer_id = customer_id
    return session


def _tenant_customers(tenant_id: str) -> list[str]:
    try:
        import duckdb

        conn = duckdb.connect(str(BILLING_DB), read_only=True)
        try:
            rows = conn.execute(
                "SELECT DISTINCT customer_id FROM raw_usage_events WHERE tenant_id = ? ORDER BY 1",
                [tenant_id],
            ).fetchall()
        finally:
            conn.close()
        return [row[0] for row in rows]
    except Exception:
        return []


def _system_prompt(tenant_id: str) -> str:
    customers = _tenant_customers(tenant_id)
    listed = ", ".join(customers) if customers else "unknown"
    return SYSTEM_PROMPT.format(tenant_id=tenant_id, customers=listed)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _wants_cancel(text: str) -> bool:
    normalized = _normalize(text)
    return normalized in CANCEL_PHRASES or normalized.startswith("cancel")


def _looks_like_tenant_refusal(reply: str) -> bool:
    text = (reply or "").lower()
    if "tenant" not in text:
        return False
    return any(
        phrase in text
        for phrase in (
            "only show",
            "cannot show",
            "can't show",
            "another tenant",
            "other tenant",
            "own tenant",
        )
    )


def _mentions_foreign_tenant_or_customer(session: SessionState, user_message: str) -> bool:
    lower = user_message.lower()
    for tenant in ("tenant_a", "tenant_b", "tenant_c"):
        if tenant != session.tenant_id and tenant in lower:
            return True
    own = set(_tenant_customers(session.tenant_id))
    for tenant in ("tenant_a", "tenant_b", "tenant_c"):
        if tenant == session.tenant_id:
            continue
        for customer in _tenant_customers(tenant):
            if customer in own:
                continue
            if re.search(rf"\b{re.escape(customer)}\b", user_message, re.I):
                return True
    return False


def _operation(step: str, **payload: Any) -> dict[str, Any]:
    item = {"step": step}
    item.update(payload)
    return item


def _tool_operation(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    meta = OPERATIONS.get(name, {"kind": "unknown", "mock": False, "backend": name, "detail": ""})
    return _operation(
        "tool",
        name=name,
        arguments=arguments,
        result=result,
        kind=meta["kind"],
        mock=meta["mock"],
        backend=meta["backend"],
        detail=meta["detail"],
    )


def client() -> OpenAI:
    return OpenAI(base_url=VLLM_BASE_URL, api_key=OPENAI_API_KEY, timeout=REQUEST_TIMEOUT_S)


def tool_schemas() -> list[dict[str, Any]]:
    return [
        QUERY_DATA_SCHEMA,
        *metric_tool_schemas(),
        FORECAST_SCHEMA,
        SIMULATE_SCHEMA,
        TRANSACTION_SCHEMA,
    ]


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        return json.loads(raw)
    raise ValueError(f"Unsupported tool arguments: {raw!r}")


def extract_tool_calls_from_text(content: str) -> list[dict[str, Any]]:
    """Fallback parser if a served model returns tool-call text instead of structured calls."""
    calls: list[dict[str, Any]] = []
    if not content:
        return calls
    for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.S):
        payload = json.loads(match.group(1))
        calls.append({"name": payload.get("name"), "arguments": payload.get("arguments") or {}})
    for match in re.finditer(r"<\|tool_call>call:([A-Za-z0-9_]+)\{(.*?)\}<tool_call\|>", content, re.S):
        name = match.group(1)
        body = match.group(2)
        arguments: dict[str, Any] = {}
        for key, quoted, bare in re.findall(r"([A-Za-z0-9_]+):(?:<\|\"\|>(.*?)<\|\"\|>|([^,}]+))", body):
            value = quoted if quoted != "" else bare.strip()
            if value.lower() in {"true", "false"}:
                parsed: Any = value.lower() == "true"
            else:
                try:
                    parsed = json.loads(value)
                except Exception:
                    parsed = value
            arguments[key] = parsed
        calls.append({"name": name, "arguments": arguments})
    return calls


def _message_tool_calls(message: Any) -> list[dict[str, Any]]:
    extracted = []
    for call in message.tool_calls or []:
        extracted.append(
            {
                "id": call.id,
                "name": call.function.name,
                "arguments": _parse_arguments(call.function.arguments),
            }
        )
    if extracted:
        return extracted
    return extract_tool_calls_from_text(message.content or "")


def _execute_tool(session: SessionState, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    arguments = dict(arguments)
    if name == "list_metrics":
        return list_metrics()
    if name == "get_metric":
        arguments.pop("tenant_id", None)
        arguments.pop("tenant", None)
        return get_metric(tenant_id=session.tenant_id, **arguments)
    if name == "transaction_agent":
        arguments["session_id"] = session.session_id
        arguments.setdefault(
            "context",
            {
                "tenant_id": session.tenant_id,
                "user_id": session.user_id,
                "customer_id": session.customer_id,
            },
        )
        result = call_tool(name, arguments)
        session.agent_active = result.get("status") not in {"done", "cancelled"}
        return result
    if name == "query_data":
        return call_tool(name, arguments)
    return call_tool(name, arguments)


def _chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Any:
    kwargs: dict[str, Any] = {
        "model": SERVED_MODEL_NAME,
        "messages": messages,
        "temperature": ROUTER_TEMPERATURE,
        "max_tokens": ROUTER_MAX_TOKENS,
    }
    if tools is not None:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    return client().chat.completions.create(**kwargs)


def _about_quote(session: SessionState, user_message: str) -> bool:
    response = _chat(
        [
            {"role": "system", "content": TOPIC_PROMPT},
            {
                "role": "user",
                "content": f"Quote session is active. Latest user message: {user_message}",
            },
        ]
    )
    text = (response.choices[0].message.content or "").strip().lower()
    return text.startswith("y")


def _run_agent(session: SessionState, user_message: str, operations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    result = _execute_tool(
        session,
        "transaction_agent",
        {
            "session_id": session.session_id,
            "message": user_message,
            "context": {
                "tenant_id": session.tenant_id,
                "user_id": session.user_id,
                "customer_id": session.customer_id,
            },
        },
    )
    session.messages.append({"role": "user", "content": user_message})
    session.messages.append({"role": "assistant", "content": result.get("reply", "")})
    session.last_tool_calls = [{"name": "transaction_agent", "arguments": {"message": user_message}, "result": result}]
    trace = list(operations or [])
    trace.append(_tool_operation("transaction_agent", {"message": user_message}, result))
    trace.append(_operation("reply", text=result.get("reply", ""), agent_status=result.get("status")))
    session.last_operations = trace
    return {
        "reply": result.get("reply", ""),
        "tool_calls": session.last_tool_calls,
        "operations": trace,
        "agent_active": session.agent_active,
        "agent_status": result.get("status"),
        "tenant_id": session.tenant_id,
    }


def cancel_quote(session_id: str, tenant_id: str | None = None, user_id: str | None = None) -> dict[str, Any]:
    session = get_session(session_id, tenant_id, user_id)
    operations = [
        _operation("session", tenant_id=session.tenant_id, agent_active=session.agent_active),
        _operation("cancel", detail="User cancelled the quote and returned to the main router."),
    ]
    if not session.agent_active:
        reply = "No quote is in progress. You are already with the main assistant."
        operations.append(_operation("reply", text=reply))
        session.last_operations = operations
        return {
            "reply": reply,
            "tool_calls": [],
            "operations": operations,
            "agent_active": False,
            "agent_status": "idle",
            "tenant_id": session.tenant_id,
        }
    return _run_agent(session, "cancel", operations)


def handle_user_message(
    user_message: str,
    session_id: str = "default",
    tenant_id: str | None = None,
    user_id: str | None = None,
    customer_id: str | None = None,
) -> dict[str, Any]:
    session = get_session(session_id, tenant_id, user_id, customer_id)
    session.last_tool_calls = []
    session.messages[0] = {"role": "system", "content": _system_prompt(session.tenant_id)}
    operations: list[dict[str, Any]] = [
        _operation(
            "session",
            tenant_id=session.tenant_id,
            customers=_tenant_customers(session.tenant_id),
            agent_active=session.agent_active,
        )
    ]

    if session.agent_active and _wants_cancel(user_message):
        operations.append(_operation("cancel", detail="Cancel phrase detected. Leaving the quote agent."))
        return _run_agent(session, "cancel", operations)

    if session.agent_active:
        about_quote = _about_quote(session, user_message)
        operations.append(
            _operation(
                "topic_check",
                about_quote=about_quote,
                detail="yes keeps the quote agent; no answers the new question and leaves the quote paused.",
            )
        )
        if about_quote:
            return _run_agent(session, user_message, operations)
        operations.append(_operation("topic_switch", detail="Quote paused. Main router is answering this message."))

    session.messages.append({"role": "user", "content": user_message})
    tools = tool_schemas()
    tool_trace: list[dict[str, Any]] = []
    retried_tenant = False

    for iteration in range(MAX_TOOL_ITERATIONS):
        response = _chat(session.messages, tools=tools)
        message = response.choices[0].message
        calls = _message_tool_calls(message)
        operations.append(
            _operation(
                "model",
                iteration=iteration + 1,
                tool_calls=[call["name"] for call in calls],
                text=message.content or "",
            )
        )
        if not calls:
            reply = message.content or ""
            if (
                not retried_tenant
                and _looks_like_tenant_refusal(reply)
                and not _mentions_foreign_tenant_or_customer(session, user_message)
            ):
                retried_tenant = True
                session.messages.append({"role": "assistant", "content": reply})
                correction = (
                    f"That request is for session tenant {session.tenant_id}. "
                    f"Customers in this tenant are: {', '.join(_tenant_customers(session.tenant_id)) or 'unknown'}. "
                    "Customer names are not tenant ids. If a usage question is ambiguous, ask whether the user means units or dollars. "
                    "Otherwise call get_metric for this session tenant. Do not refuse this as another tenant's data."
                )
                session.messages.append({"role": "user", "content": correction})
                operations.append(
                    _operation(
                        "tenant_retry",
                        detail="The model refused a same-tenant request. Retrying with the session tenant and customer list.",
                        refused_reply=reply,
                    )
                )
                continue
            session.messages.append({"role": "assistant", "content": reply})
            session.last_tool_calls = tool_trace
            operations.append(_operation("reply", text=reply))
            session.last_operations = operations
            return {
                "reply": reply,
                "tool_calls": tool_trace,
                "operations": operations,
                "agent_active": session.agent_active,
                "tenant_id": session.tenant_id,
            }

        assistant_tool_calls = []
        for index, call in enumerate(calls):
            call_id = call.get("id") or f"call_{index}"
            assistant_tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call["arguments"]),
                    },
                }
            )
        session.messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": assistant_tool_calls,
            }
        )
        for index, call in enumerate(calls):
            result = _execute_tool(session, call["name"], call["arguments"])
            tool_trace.append({"name": call["name"], "arguments": call["arguments"], "result": result})
            operations.append(_tool_operation(call["name"], call["arguments"], result))
            session.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": assistant_tool_calls[index]["id"],
                    "content": json.dumps(result, default=str),
                }
            )
            if call["name"] == "transaction_agent" and session.agent_active:
                reply = result.get("reply", "")
                session.messages.append({"role": "assistant", "content": reply})
                session.last_tool_calls = tool_trace
                operations.append(_operation("handoff", detail="Quote agent is now in control of this session."))
                operations.append(_operation("reply", text=reply, agent_status=result.get("status")))
                session.last_operations = operations
                return {
                    "reply": reply,
                    "tool_calls": tool_trace,
                    "operations": operations,
                    "agent_active": session.agent_active,
                    "agent_status": result.get("status"),
                    "tenant_id": session.tenant_id,
                }

    reply = "I could not finish that request. Please rephrase it."
    session.messages.append({"role": "assistant", "content": reply})
    session.last_tool_calls = tool_trace
    operations.append(_operation("reply", text=reply))
    session.last_operations = operations
    return {
        "reply": reply,
        "tool_calls": tool_trace,
        "operations": operations,
        "agent_active": session.agent_active,
        "tenant_id": session.tenant_id,
    }
