"""Fake platform agent that owns quote-session state."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

REQUIRED_FIELDS = ("customer", "product", "quantity", "term", "region")
QUOTE_ID = "Q-10042"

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


def _extract_fields(message: str, existing: dict[str, Any]) -> dict[str, Any]:
    text = message.strip()
    lower = text.lower()
    found: dict[str, Any] = {}

    customer_match = re.search(
        r"\b(?:for|customer)\s+([A-Z][A-Za-z0-9&.\- ]{1,40}?)(?:\s+(?:for|with|in|on|qty|quantity)|[.,]|$)",
        text,
    )
    if customer_match:
        found["customer"] = customer_match.group(1).strip()
    elif "customer" not in existing:
        named = re.search(r"\b(Acme|Globex|Initech|Umbrella|Stark|Wayne|Hooli|Soylent)\b", text, re.I)
        if named:
            found["customer"] = named.group(1)

    qty_match = re.search(r"\b(\d+)\s*(?:seats?|licenses?|units?|qty|quantity)\b", lower)
    if not qty_match:
        qty_match = re.search(r"\b(?:quantity|qty)\s*(?:of\s*)?(\d+)\b", lower)
    if qty_match:
        found["quantity"] = int(qty_match.group(1))

    product_match = re.search(
        r"\b(starter|growth|enterprise|low(?:\s+tier)?|mid(?:\s+tier)?|high(?:\s+tier)?|platform|analytics)\b",
        lower,
    )
    if product_match:
        found["product"] = product_match.group(1)

    term_match = re.search(r"\b(\d+)\s*(?:month|months|year|years|quarter|quarters)\b", lower)
    if term_match:
        found["term"] = term_match.group(0)
    elif re.search(r"\bannual(?:ly)?\b", lower):
        found["term"] = "12 months"
    elif re.search(r"\bmonthly\b", lower):
        found["term"] = "1 month"

    region_match = re.search(r"\b(west|east|north|south|emea|apac|amer)\b", lower)
    if region_match:
        found["region"] = region_match.group(1)

    return found


def _missing(fields: dict[str, Any]) -> list[str]:
    return [name for name in REQUIRED_FIELDS if not fields.get(name)]


def _ask_for(field: str) -> str:
    prompts = {
        "customer": "Which customer is this quote for?",
        "product": "Which product should I quote?",
        "quantity": "How many seats should I include?",
        "term": "What term should the quote cover?",
        "region": "Which region is this quote for?",
    }
    return prompts[field]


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
            session.finished = True
            session.awaiting_confirmation = False
            session.quote_id = QUOTE_ID
            return AgentReply(
                reply=f"Quote created. Your quote id is {QUOTE_ID}.",
                status="done",
                quote_id=QUOTE_ID,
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
                reply=_ask_for(missing[0]),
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

    missing = _missing(session.fields)
    if missing:
        return AgentReply(
            reply=_ask_for(missing[0]),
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
    return (
        "Please confirm this quote: "
        f"customer {fields['customer']}, product {fields['product']}, "
        f"quantity {fields['quantity']}, term {fields['term']}, region {fields['region']}. "
        "Reply yes to create it, or no to cancel."
    )
