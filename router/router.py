"""Routing loop, tool execution, and platform-agent handoff state."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx
from openai import BadRequestError, OpenAI

from config import (
    DEFAULT_CUSTOMER_ID,
    DEFAULT_TENANT_ID,
    DEFAULT_USER_ID,
    MAX_TOOL_ITERATIONS,
    MODEL_CONTEXT_MARGIN,
    MODEL_HISTORY_MESSAGES,
    MODEL_TOOL_CHAR_LIMIT,
    MODEL_TOOL_ROW_LIMIT,
    OPENAI_API_KEY,
    REQUEST_TIMEOUT_S,
    ROUTER_MAX_TOKENS,
    ROUTER_TEMPERATURE,
    SERVED_MODEL_NAME,
    VLLM_BASE_URL,
    BILLING_DB,
    get_model,
)
from router.semantic_tool import compare_metric, get_metric, list_metrics, metric_tool_schemas
from router.explain_tool import EXPLAIN_SCHEMA, explain_change
from config import ENABLE_SPIKE_TOOL
from router.semantic_tool import get_metric, list_metrics, metric_tool_schemas
from router.spike_tool import OPERATION as SPIKE_OPERATION
from router.spike_tool import SPIKE_SCHEMA, SYSTEM_PROMPT_RULE as SPIKE_PROMPT_RULE
from router.spike_tool import TOOL_NAME as SPIKE_TOOL_NAME
from router.spike_tool import find_usage_spikes
from router.tools import (
    FORECAST_SCHEMA,
    OBSERVABILITY_SCHEMA,
    QUERY_DATA_SCHEMA,
    RECOMMEND_PLAN_SCHEMA,
    RECOMMEND_PRODUCTS_SCHEMA,
    TRANSACTION_SCHEMA,
    call_tool,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("router")

SYSTEM_PROMPT = """You route requests for a business assistant. You do not compute numbers and you do not invent values.

Current session tenant: {tenant_id}
Billing customers in this tenant: {customers}

Rules:
- Never do math. Never invent missing values, discounts, dates, quantities, or defaults such as the mid tier.
- If a required field for a forecast or what-if tool is missing, ask one short question. Do not guess. Words like usual, typical, normal, or standard are missing values.
- For historical seats or revenue by tier or region, call query_data. Never answer those numbers from memory and never compute them.
- For usage, billing, or agent questions, call get_metric. Never answer those numbers from memory and never compute them.
- For a question that compares two periods, such as this quarter versus last quarter, call compare_metric instead of calling get_metric twice and computing the change yourself.
- If a usage question could mean more than one metric, for example units versus dollars, ask which one before calling get_metric.
- If no metric matches, say that metric is not available and list the closest available ones. Never invent a definition. Headcount and satisfaction are not active_agents.
- Never do math. Never invent missing values, discounts, dates, quantities, or defaults.
- If a required field for a forecast or recommendation is missing, ask one short question. Do not guess. Words like usual, typical, normal, or standard are missing values.
- For historical internet usage in GB, or to list CRM accounts, call query_data. Never answer those numbers from memory.
- For billing usage, dollars, or agent questions about Acme, ZeroCo, UpgradeCo, or other billing customers, call get_metric.
- If a billing usage question could mean units versus dollars, ask which one before calling get_metric.
- If no metric matches, say that metric is not available and list the closest available ones. Never invent a definition.
- For why a billed amount or usage changed, or to compare two periods, call explain_change. If the user does not say what to break it down by, use customer, or event_type when one customer is named.
- Never write SQL.
- For internet usage forecasts, call forecast_usage. Horizon must be next_week, next_month, or next_3_months. Ask if the account or horizon is missing.
- To suggest a product for an account, call recommend_products. To suggest a subscription plan, call recommend_subscription_plan.
- For transactions such as creating a quote, call transaction_agent with the user's words. Do not collect quote fields yourself.
- For questions about model health, queues, GPU, memory, latency, throughput, recent turns, or saved evals, call get_observability. Never invent those infra numbers.
- After a tool returns, explain the result in plain business language. Copy every metric value exactly as returned, with no rounding. For forecasts, include predicted_usage_gb and usage_band. For metrics, quote the metric definition text and the time period. For observability, copy the returned serving, queue, GPU, and latency values. GPU memory percent and GPU compute utilization are different fields.
- Billing customer names such as Acme, ZeroCo, or UpgradeCo are customers, not tenants. CRM accounts are company names such as North Wellness.
- The metric tool always reads only the current session tenant. Never pass a tenant id. If the user names another tenant or a customer that is not in this tenant, still call get_metric for this session tenant and then say you can only show this tenant's data.
- Keep answers short and concrete.
"""

if ENABLE_SPIKE_TOOL:
    SYSTEM_PROMPT += SPIKE_PROMPT_RULE

OPERATIONS = {
    "query_data": {
        "kind": "datastore",
        "mock": False,
        "backend": "SQLite data/crm.sqlite, daily internet usage and accounts",
        "detail": "Sums historical internet usage in GB or lists accounts. This is a query, not a model.",
        "model_chooses": "question_type and optional account, type, region, or date filters",
        "router_runs": "SQLite usage totals or account rows",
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
    "compare_metric": {
        "kind": "semantic",
        "mock": False,
        "backend": "dbt MetricFlow on data/billing.duckdb, via two get_metric calls",
        "detail": "Runs the governed metric for two periods and returns the percent change. The model does not compute the change.",
        "model_chooses": "metric, current_range, previous_range, and filters",
        "router_runs": "two governed metric queries with the session tenant injected",
    },
    "forecast_revenue": {
        "kind": "mock_model",
        "mock": True,
        "backend": "mock forecast formula in router/tools.py",
        "detail": "There is no trained forecasting model yet. The tool returns a fixed mock series.",
        "model_chooses": "tier and horizon in quarters",
        "router_runs": "mock low/base/high series",
    },
    "explain_change": {
        "kind": "semantic",
        "mock": False,
        "backend": "governed metric, run for two periods",
        "detail": "Ranks what drove a change. All arithmetic is done in code.",
        "model_chooses": "metric, periods, breakdown dimension, filters",
        "router_runs": "two governed queries with the session tenant injected, then the differences",
    },
    "forecast_usage": {
        "kind": "model",
        "mock": False,
        "backend": "trained usage forecast in data/crm_models/forecast.joblib",
        "detail": "Predicts internet usage in GB for next week, next month, or next 3 months, plus a usage band.",
        "model_chooses": "account and horizon",
        "router_runs": "loads the forecast model and returns predicted GB and band",
    },
    "recommend_products": {
        "kind": "model",
        "mock": False,
        "backend": "product recommender in data/crm_models/product_recommender.joblib",
        "detail": "Recommends products from similar accounts, account type, and purchase patterns.",
        "model_chooses": "account and optional limit",
        "router_runs": "nearest-neighbor product recommendations",
    },
    "recommend_subscription_plan": {
        "kind": "model",
        "mock": False,
        "backend": "plan recommender in data/crm_models/plan_recommender.joblib",
        "detail": "Recommends a subscription plan from similar accounts of the same type.",
        "model_chooses": "account and optional limit",
        "router_runs": "nearest-neighbor plan recommendations",
    },
    "transaction_agent": {
        "kind": "agent",
        "mock": False,
        "backend": "quote agent in router/mock_agent.py writing data/crm.sqlite",
        "detail": "Collects quote fields, shows recommendations, and writes a confirmed quote.",
        "model_chooses": "to hand the quote request to the quote agent",
        "router_runs": "quote session, confirmation, and cancel",
    },
    "get_observability": {
        "kind": "observe",
        "mock": False,
        "backend": "vLLM metrics, GPU, host, and data/observe.sqlite",
        "detail": "Returns live serving, queue, GPU, host, flow, recent-turn, and eval numbers.",
        "model_chooses": "topic: serving, queues, gpu, host, flows, recent, evals, or all",
        "router_runs": "scrapes live collectors and the observability store",
    },
}

if ENABLE_SPIKE_TOOL:
    OPERATIONS[SPIKE_TOOL_NAME] = SPIKE_OPERATION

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
no = the user clearly changed topic, for example asking about usage, a forecast, a recommendation, or model health, queues, or GPU.
"""


class SessionState:
    def __init__(self, session_id: str, tenant_id: str, user_id: str, customer_id: str = ""):
        self.session_id = session_id
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.customer_id = customer_id
        self.question = ""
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
        EXPLAIN_SCHEMA,
        FORECAST_SCHEMA,
        RECOMMEND_PRODUCTS_SCHEMA,
        RECOMMEND_PLAN_SCHEMA,
        TRANSACTION_SCHEMA,
        OBSERVABILITY_SCHEMA,
        *([SPIKE_SCHEMA] if ENABLE_SPIKE_TOOL else []),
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


def _clean_arguments(session: SessionState, arguments: dict[str, Any]) -> dict[str, Any]:
    """Repair the loose arguments small models send, before a metric tool runs."""
    for key in ("filters", "group_by"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip()[:1] in ("{", "["):
            try:
                arguments[key] = json.loads(value)
            except ValueError:
                pass
    for key in list(arguments):
        if arguments[key] in (None, "", "null", {}, []):
            del arguments[key]
    if "limit" in arguments and str(arguments["limit"]).strip() in ("0", "-1"):
        del arguments["limit"]
    # If the question names one customer and the model forgot the filter, add it.
    names = {c for t in ("tenant_a", "tenant_b", "tenant_c") for c in _tenant_customers(t)}
    named = [c for c in names if re.search(rf"\b{re.escape(c)}\b", session.question, re.I)]
    filters = arguments.get("filters", {})
    if len(named) == 1 and isinstance(filters, dict) and "customer" not in filters:
        arguments["filters"] = {**filters, "customer": named[0]}
    # A single "June 2026" in the question wins over the period the model guessed.
    months = ["january", "february", "march", "april", "may", "june", "july",
              "august", "september", "october", "november", "december"]
    found = re.findall(rf"\b({'|'.join(months)})\s+(20\d\d)\b", session.question, re.I)
    if len(found) == 1:
        period = f"{found[0][1]}-{months.index(found[0][0].lower()) + 1:02d}"
        if "break_down_by" in arguments:
            arguments["current_period"] = period
            arguments.pop("previous_period", None)
        else:
            arguments["time_range"] = period
    return arguments


def _execute_tool(session: SessionState, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    arguments = dict(arguments)
    if name in ("get_metric", "explain_change"):
        arguments = _clean_arguments(session, arguments)
    if name == SPIKE_TOOL_NAME:
        if not ENABLE_SPIKE_TOOL:
            return {"error": f"Unknown tool {name}"}
        return find_usage_spikes(arguments, tenant_id=session.tenant_id)
    if name == "list_metrics":
        return list_metrics()
    if name == "get_metric":
        arguments.pop("tenant_id", None)
        arguments.pop("tenant", None)
        return get_metric(tenant_id=session.tenant_id, **arguments)
    if name == "compare_metric":
        arguments.pop("tenant_id", None)
        arguments.pop("tenant", None)
        result = compare_metric(tenant_id=session.tenant_id, **arguments)
        if result.get("error") == "unknown_metric":
            result["note"] = "No values were queried. List the metric names only, with no numbers."
        return result
    if name == "explain_change":
        arguments.pop("tenant_id", None)
        arguments.pop("tenant", None)
        try:
            return explain_change(tenant_id=session.tenant_id, **arguments)
        except TypeError as exc:
            return {"error": str(exc)}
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
    if name == "get_observability":
        return call_tool(name, arguments)
    return call_tool(name, arguments)


def compact_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep tool payloads small enough for the served context window."""
    payload = dict(result)
    rows = payload.get("rows")
    if isinstance(rows, list) and len(rows) > MODEL_TOOL_ROW_LIMIT:
        payload["rows"] = rows[:MODEL_TOOL_ROW_LIMIT]
        payload["row_count"] = payload.get("row_count", len(rows))
        payload["truncated"] = True
        payload["note"] = (
            f"Showing {MODEL_TOOL_ROW_LIMIT} of {payload['row_count']} rows. "
            "Ask for a total or a narrower filter if you need a smaller result."
        )
    recommendations = payload.get("recommendations")
    if isinstance(recommendations, list):
        trimmed = []
        for item in recommendations:
            if not isinstance(item, dict):
                trimmed.append(item)
                continue
            copy = dict(item)
            names = copy.get("used_by_names")
            if isinstance(names, list) and len(names) > 3:
                copy["used_by_names"] = names[:3]
            trimmed.append(copy)
        payload["recommendations"] = trimmed
    text = json.dumps(payload, default=str)
    if len(text) > MODEL_TOOL_CHAR_LIMIT:
        payload = {
            "truncated": True,
            "summary": text[: MODEL_TOOL_CHAR_LIMIT - 200],
            "note": "The tool result was shortened to fit the model context window.",
        }
    return payload


def trim_messages(messages: list[dict[str, Any]], keep: int | None = None) -> list[dict[str, Any]]:
    """Keep the system prompt and the most recent turns."""
    if not messages:
        return messages
    limit = MODEL_HISTORY_MESSAGES if keep is None else keep
    if len(messages) <= limit + 1:
        return list(messages)
    system = messages[0]
    recent = messages[1:][-limit:]
    while recent and recent[0].get("role") == "tool":
        recent = recent[1:]
    return [system, *recent]


def _short_tool_content(content: str) -> str:
    text = content or ""
    if len(text) <= 240:
        return text
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text[:240]
    if not isinstance(payload, dict):
        return text[:240]
    keep = {
        key: payload[key]
        for key in (
            "question_type",
            "value",
            "unit",
            "account_name",
            "predicted_usage_gb",
            "usage_band",
            "metric",
            "topic",
            "error",
            "row_count",
        )
        if key in payload
    }
    keep["truncated"] = True
    keep["note"] = "Earlier tool details were omitted after the answer was written."
    return json.dumps(keep, default=str)


def compact_finished_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shrink tool payloads from completed turns so later questions still fit."""
    last_reply = -1
    for index, message in enumerate(messages):
        if message.get("role") == "assistant" and not message.get("tool_calls"):
            last_reply = index
    compacted: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if message.get("role") == "tool" and index < last_reply:
            item = dict(message)
            item["content"] = _short_tool_content(str(message.get("content") or ""))
            compacted.append(item)
        else:
            compacted.append(message)
    return compacted


def _context_budget() -> int:
    return max(1024, int(get_model().get("max_model_len") or 4096) - MODEL_CONTEXT_MARGIN)


def estimate_prompt_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    blob = json.dumps({"messages": messages, "tools": tools or []}, default=str)
    return max(1, (len(blob) // 3) + (8 * len(messages)))


def prompt_token_count(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    payload: dict[str, Any] = {
        "model": SERVED_MODEL_NAME,
        "messages": messages,
        "add_generation_prompt": True,
    }
    if tools is not None:
        payload["tools"] = tools
    url = VLLM_BASE_URL.rsplit("/v1", 1)[0] + "/tokenize"
    try:
        response = httpx.post(url, json=payload, timeout=4.0)
        response.raise_for_status()
        count = response.json().get("count")
        if isinstance(count, int):
            return count
    except Exception:
        logger.debug("Tokenize endpoint unavailable; using a character estimate")
    return estimate_prompt_tokens(messages, tools)


def _current_turn_start(messages: list[dict[str, Any]]) -> int:
    for index in range(len(messages) - 1, 0, -1):
        if messages[index].get("role") == "user":
            return index
    return 1


def fit_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    keep: int | None = None,
) -> list[dict[str, Any]]:
    """Drop or shrink older turns until the prompt fits the served context window."""
    fitted = compact_finished_tool_messages(trim_messages(messages, keep=keep))
    budget = _context_budget()
    while len(fitted) > 2 and prompt_token_count(fitted, tools) > budget:
        current = _current_turn_start(fitted)
        if current <= 1:
            break
        next_user = next(
            (index for index in range(2, current) if fitted[index].get("role") == "user"),
            None,
        )
        if next_user is None:
            break
        fitted = [fitted[0], *fitted[next_user:]]
        fitted = compact_finished_tool_messages(fitted)
    if prompt_token_count(fitted, tools) > budget:
        shrunk = []
        for message in fitted:
            if message.get("role") == "tool":
                item = dict(message)
                item["content"] = _short_tool_content(str(message.get("content") or ""))
                shrunk.append(item)
            else:
                shrunk.append(message)
        fitted = shrunk
    return fitted


def _is_context_overflow(exc: Exception) -> bool:
    text = str(exc).lower()
    return "maximum context length" in text or "input_tokens" in text


def _chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Any:
    fitted = fit_messages(messages, tools)
    kwargs: dict[str, Any] = {
        "model": SERVED_MODEL_NAME,
        "messages": fitted,
        "temperature": ROUTER_TEMPERATURE,
        "max_tokens": ROUTER_MAX_TOKENS,
    }
    if tools is not None:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    try:
        return client().chat.completions.create(**kwargs)
    except BadRequestError as exc:
        if not _is_context_overflow(exc):
            raise
        logger.warning("Context window exceeded; retrying with a shorter history")
        for keep in (6, 4, 2):
            kwargs["messages"] = fit_messages(messages, tools, keep=keep)
            kwargs["max_tokens"] = min(ROUTER_MAX_TOKENS, 512)
            try:
                return client().chat.completions.create(**kwargs)
            except BadRequestError as retry_exc:
                if not _is_context_overflow(retry_exc):
                    raise
        raise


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
    session.question = user_message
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
            session.messages = compact_finished_tool_messages(session.messages)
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
                    "content": json.dumps(compact_tool_result(result), default=str),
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
    session.messages = compact_finished_tool_messages(session.messages)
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
