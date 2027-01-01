"""Quote agent that collects CRM account, product, and plan fields."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from router.crm import create_quote, list_accounts, recommend_products, recommend_subscription_plan, resolve_account

REQUIRED_FIELDS = ("customer", "product", "quantity")
YES_WORDS = {"yes", "y", "confirm", "confirmed", "ok", "okay", "sure", "please do", "go ahead"}
NO_WORDS = {"no", "n", "cancel", "cancelled", "stop", "never mind", "nevermind"}


class AgentContext(BaseModel):
    customer_id: str | None = None
    user_id: str | None = None
    tenant_id: str | None = None


class AgentReply(BaseModel):
    reply: str
    status: str
    quote_id: str | None = None
    collected: dict[str, Any] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)


class QuoteSession(BaseModel):
    session_id: str
    fields: dict[str, Any] = Field(default_factory=dict)
    awaiting_confirmation: bool = False
    finished: bool = False
    cancelled: bool = False
    quote_id: str | None = None


_SESSIONS: dict[str, QuoteSession] = {}


def reset_sessions(session_id: str | None = None) -> None:
    if session_id is None:
        _SESSIONS.clear()
    else:
        _SESSIONS.pop(session_id, None)


def get_session(session_id: str) -> QuoteSession:
    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = QuoteSession(session_id=session_id)
    return _SESSIONS[session_id]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _account_names() -> list[str]:
    try:
        return [item["name"] for item in list_accounts()]
    except Exception:
        return []


def _extract_fields(message: str, existing: dict[str, Any]) -> dict[str, Any]:
    text = message.strip()
    lower = text.lower()
    found: dict[str, Any] = {}

    for name in sorted(_account_names(), key=len, reverse=True):
        if name.lower() in lower:
            found["customer"] = name
            break
    if "customer" not in found:
        customer_match = re.search(
            r"\b(?:for|account|customer)\s+([A-Z][A-Za-z0-9&.\- ]{1,40}?)(?:\s+(?:for|with|in|on|qty|quantity)|[.,]|$)",
            text,
        )
        if customer_match:
            found["customer"] = customer_match.group(1).strip()

    qty_match = re.search(r"\b(\d+)\s*(?:seats?|licenses?|units?|qty|quantity|items?)\b", lower)
    if not qty_match:
        qty_match = re.search(r"\b(?:quantity|qty)\s*(?:of\s*)?(\d+)\b", lower)
    if qty_match:
        found["quantity"] = int(qty_match.group(1))

    product_match = re.search(r"\b(P\d{3})\b", text, re.I)
    if product_match:
        found["product"] = product_match.group(1).upper()
    plan_match = re.search(r"\b((?:retail|health|ent)-[a-z]+)\b", lower)
    if plan_match:
        found["plan"] = plan_match.group(1)

    return found


def _missing(fields: dict[str, Any]) -> list[str]:
    return [name for name in REQUIRED_FIELDS if not fields.get(name)]


def _recommendation_text(customer: str) -> str:
    try:
        products = recommend_products(customer, limit=3)["recommendations"]
        plans = recommend_subscription_plan(customer, limit=1)["recommendations"]
    except Exception:
        return ""
    product_bits = ", ".join(
        f"{item['name']} ({item['product_id']}"
        + (f", used by {', '.join(item.get('used_by_names') or [])}" if item.get("used_by_names") else "")
        + ")"
        for item in products
    )
    plan_bit = ""
    if plans:
        used = plans[0].get("used_by_names") or []
        used_bit = f", used by {', '.join(used)}" if used else ""
        plan_bit = f" Suggested plan: {plans[0]['name']} ({plans[0]['plan_id']}{used_bit})."
    if not product_bits:
        return plan_bit
    return f" Suggested products: {product_bits}.{plan_bit}"


def _ask_for(field: str, fields: dict[str, Any]) -> str:
    if field == "customer":
        return "Which account is this quote for?"
    if field == "product":
        extra = _recommendation_text(str(fields.get("customer") or ""))
        return f"Which product should I quote?{extra}"
    return "How many units should I include?"


def handle_message(session_id: str, message: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Advance one quote session. The agent collects fields and confirms writes itself."""
    try:
        AgentContext.model_validate(context or {})
    except ValidationError as exc:
        return AgentReply(
            reply=f"The agent context was invalid: {exc}",
            status="needs_input",
        ).model_dump()

    session = get_session(session_id)
    normalized = _normalize(message)
    if session.finished or session.cancelled:
        restart = any(word in normalized for word in ("quote", "create", "new"))
        if restart:
            _SESSIONS[session_id] = QuoteSession(session_id=session_id)
            session = _SESSIONS[session_id]
        elif session.finished:
            return AgentReply(
                reply=f"Quote {session.quote_id} is already complete.",
                status="done",
                quote_id=session.quote_id,
                collected=session.fields,
            ).model_dump()
        else:
            return AgentReply(
                reply="This quote was cancelled.",
                status="cancelled",
                collected=session.fields,
            ).model_dump()
    cancel_phrases = NO_WORDS | {"cancel quote", "stop quote", "exit", "exit quote", "back", "back to router", "abort"}
    if normalized in cancel_phrases or normalized.startswith("cancel") or "cancel the quote" in normalized:
        session.cancelled = True
        session.awaiting_confirmation = False
        return AgentReply(
            reply="Okay, I cancelled the quote. You are back with the main assistant.",
            status="cancelled",
            collected=session.fields,
        ).model_dump()
    if session.awaiting_confirmation:
        if normalized in YES_WORDS or normalized.startswith("yes"):
            try:
                saved = create_quote(
                    session.fields["customer"],
                    session.fields["product"],
                    session.fields.get("plan"),
                    int(session.fields["quantity"]),
                )
            except Exception as exc:
                return AgentReply(
                    reply=f"I could not create the quote: {exc}",
                    status="needs_input",
                    collected=session.fields,
                ).model_dump()
            session.finished = True
            session.awaiting_confirmation = False
            session.quote_id = saved["quote_id"]
            return AgentReply(
                reply=f"Quote created. Your quote id is {saved['quote_id']}.",
                status="done",
                quote_id=saved["quote_id"],
                collected=session.fields,
            ).model_dump()
        if normalized in NO_WORDS or normalized.startswith("no") or "cancel" in normalized:
            session.cancelled = True
            session.awaiting_confirmation = False
            return AgentReply(
                reply="Okay, I cancelled the quote.",
                status="cancelled",
                collected=session.fields,
            ).model_dump()
        extracted = _extract_fields(message, session.fields)
        session.fields.update(extracted)
        missing = _missing(session.fields)
        if missing:
            session.awaiting_confirmation = False
            return AgentReply(
                reply=_ask_for(missing[0], session.fields),
                status="needs_input",
                collected=session.fields,
                missing_fields=missing,
            ).model_dump()
        return AgentReply(
            reply=_confirmation_text(session.fields),
            status="awaiting_confirmation",
            collected=session.fields,
        ).model_dump()

    extracted = _extract_fields(message, session.fields)
    session.fields.update({k: v for k, v in extracted.items() if v not in (None, "")})
    if context:
        if context.get("customer_id") and not session.fields.get("customer"):
            session.fields["customer"] = context["customer_id"]

    if session.fields.get("customer"):
        try:
            account = resolve_account(str(session.fields["customer"]))
            session.fields["customer"] = account["name"]
            session.fields["account_id"] = account["account_id"]
        except Exception:
            session.fields.pop("customer", None)

    missing = _missing(session.fields)
    if missing:
        return AgentReply(
            reply=_ask_for(missing[0], session.fields),
            status="needs_input",
            collected=session.fields,
            missing_fields=missing,
        ).model_dump()

    session.awaiting_confirmation = True
    return AgentReply(
        reply=_confirmation_text(session.fields),
        status="awaiting_confirmation",
        collected=session.fields,
    ).model_dump()


def _confirmation_text(fields: dict[str, Any]) -> str:
    plan = f", plan {fields['plan']}" if fields.get("plan") else ""
    return (
        "Please confirm this quote: "
        f"account {fields['customer']}, product {fields['product']}, "
        f"quantity {fields['quantity']}{plan}. "
        "Reply yes to create it, or no to cancel."
    )
