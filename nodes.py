"""
LangGraph node functions.

Each node is a pure (state-in -> partial-state-out) function. Side effects
happen inside the LLM client; the node itself just routes inputs to the right
prompt and merges outputs into state.

The graph wiring lives in graph.py. Keep this file free of LangGraph imports
beyond what's needed to type-hint state.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from config import settings
from prompts import (
    BOOKING_SYSTEM,
    CLASSIFIER_SYSTEM,
    ENDING_SYSTEM,
    GREETING_SYSTEM,
    OBJECTION_SYSTEM,
    OFF_TOPIC_SYSTEM,
    QUALIFICATION_SYSTEM,
)
from schemas import (
    ConversationState,
    IntentClassification,
    LeadInfo,
)

log = logging.getLogger(__name__)


# ---- Lazy LLM client construction ----
# We construct the client on demand so that:
#   1. importing this module is cheap (config errors don't crash import)
#   2. tests that patch the LLM can do so before any client is built
#   3. without a Groq key, the demo still runs in stub mode

_primary_client = None
_fallback_client = None


def _get_client(use_fallback: bool = False):
    """Return a ChatGroq client. None if no key configured (stub mode)."""
    global _primary_client, _fallback_client

    if not settings.has_llm:
        return None

    from langchain_groq import ChatGroq  # imported lazily

    if use_fallback:
        if _fallback_client is None:
            _fallback_client = ChatGroq(
                model=settings.fallback_model,
                temperature=0.2,
                max_tokens=settings.max_response_tokens,
                api_key=settings.groq_api_key,
            )
        return _fallback_client

    if _primary_client is None:
        _primary_client = ChatGroq(
            model=settings.primary_model,
            temperature=0.4,
            max_tokens=settings.max_response_tokens,
            api_key=settings.groq_api_key,
        )
    return _primary_client


def _last_user_text(state: ConversationState) -> str:
    """Most recent HumanMessage text, or empty string."""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def _conversation_excerpt(state: ConversationState, max_turns: int = 6) -> str:
    """Compact conversation text used as classifier context."""
    msgs = state.get("messages", [])[-(max_turns * 2):]
    lines = []
    for msg in msgs:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {msg.content}")
    return "\n".join(lines)


def _merge_lead_info(existing: dict, new: LeadInfo) -> dict:
    """Merge newly extracted info into existing dict. New non-null values win."""
    merged = dict(existing or {})
    for field, value in new.model_dump().items():
        if value is not None and value != "":
            merged[field] = value
    return merged


# ---- Stub responses ----
# Used when GROQ_API_KEY is not configured. Lets reviewers see the graph flow
# without burning tokens. Not great answers, but they prove the wiring works.

_STUB_RESPONSES = {
    "greeting": "Hi! I'm KeaBot, here to help you with KeaBuilder. What kind of business are you running?",
    "interested": "[stub] Tell me more about your biggest bottleneck and I'll point you to the right feature.",
    "objecting": "[stub] Totally fair concern. We have a 14-day free trial - want to see it live?",
    "ready_to_book": "Great! Book a slot at https://cal.example.com/keabuilder-demo and share your email.",
    "off_topic": "[stub] I can only help with KeaBuilder. What does your business do?",
    "ending": "Thanks for the chat! Come back any time.",
}


def _stub_classify(text: str) -> IntentClassification:
    """Cheap rule-based classifier used in stub mode."""
    t = (text or "").lower()
    if any(w in t for w in ("bye", "thanks", "goodbye", "later")):
        intent = "ending"
    elif any(w in t for w in ("book", "demo", "schedule", "call", "meeting")):
        intent = "ready_to_book"
    elif any(w in t for w in ("expensive", "price", "cost", "afford", "not now", "not sure")):
        intent = "objecting"
    elif any(w in t for w in ("weather", "joke", "code", "python", "politics")):
        intent = "off_topic"
    elif any(w in t for w in ("hi", "hello", "hey")) and len(t) < 30:
        intent = "greeting"
    else:
        intent = "interested"
    return IntentClassification(intent=intent, confidence=0.5, rationale="stub classifier")


# ---- Node: classify intent ----

def classify_intent(state: ConversationState) -> dict:
    """Run the classifier LLM call (or stub) and update intent + lead_info."""
    user_text = _last_user_text(state)
    convo = _conversation_excerpt(state)
    existing_lead = state.get("lead_info", {})

    if not settings.has_llm:
        result = _stub_classify(user_text)
    else:
        result = _classify_with_llm(user_text, convo)

    merged = _merge_lead_info(existing_lead, result.extracted_info)

    return {
        "intent": result.intent,
        "intent_confidence": result.confidence,
        "intent_rationale": result.rationale,
        "lead_info": merged,
    }


def _classify_with_llm(user_text: str, convo: str) -> IntentClassification:
    """Call the fallback (cheap) model with structured output. Retry once on validation error."""
    client = _get_client(use_fallback=True)
    structured = client.with_structured_output(IntentClassification)

    user_block = (
        f"Conversation so far:\n{convo}\n\n"
        f"Latest user message: {user_text}\n\n"
        "Classify the intent and extract any lead info present in the latest user message."
    )
    messages = [SystemMessage(content=CLASSIFIER_SYSTEM), HumanMessage(content=user_block)]

    try:
        return structured.invoke(messages)
    except (ValidationError, ValueError) as exc:
        log.warning("Classifier validation failed (%s); retrying once.", exc)
        try:
            return structured.invoke(messages)
        except Exception as exc2:  # noqa: BLE001
            log.error("Classifier failed twice; defaulting to 'interested'. err=%s", exc2)
            return IntentClassification(
                intent="interested",
                confidence=0.0,
                rationale="classifier-failed-fallback",
            )


# ---- Generic responder factory ----
# Each conversational stage has its own system prompt but identical mechanics:
# render system + history -> call primary model -> append AIMessage -> next stage.

def _make_responder(system_prompt: str, next_stage: str):
    def respond(state: ConversationState) -> dict:
        if not settings.has_llm:
            content = _STUB_RESPONSES.get(_intent_for_stage(next_stage), "[stub]")
            return _build_response_payload(content, state, next_stage)

        client = _get_client(use_fallback=False)
        messages = [SystemMessage(content=system_prompt)] + state.get("messages", [])

        try:
            ai_msg = client.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            log.warning("Primary model failed (%s); retrying with fallback model.", exc)
            try:
                fb = _get_client(use_fallback=True)
                ai_msg = fb.invoke(messages)
            except Exception as exc2:  # noqa: BLE001
                log.error("Fallback model also failed: %s", exc2)
                return _build_response_payload(
                    "Sorry, I'm having trouble responding right now. "
                    "Please try again in a moment.",
                    state,
                    next_stage,
                )

        content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
        return _build_response_payload(content, state, next_stage, ai_msg)

    return respond


def _intent_for_stage(stage: str) -> str:
    """Map stage label to a stub-key for stub mode."""
    return {
        "qualifying": "interested",
        "handling_objection": "objecting",
        "booking": "ready_to_book",
        "cold": "greeting",
        "closed": "ending",
    }.get(stage, "interested")


def _build_response_payload(
    content: str,
    state: ConversationState,
    next_stage: str,
    ai_msg: Optional[AIMessage] = None,
) -> dict:
    """Common state update returned by every responder node."""
    if ai_msg is None:
        ai_msg = AIMessage(content=content)

    new_total = state.get("total_tokens", 0)
    if ai_msg.response_metadata:
        usage = ai_msg.response_metadata.get("token_usage") or {}
        new_total += int(usage.get("total_tokens", 0))

    return {
        "messages": [ai_msg],
        "response": content,
        "stage": next_stage,
        "turn_count": state.get("turn_count", 0) + 1,
        "total_tokens": new_total,
    }


# ---- Concrete nodes ----

greeting_node       = _make_responder(GREETING_SYSTEM,      next_stage="qualifying")
qualification_node  = _make_responder(QUALIFICATION_SYSTEM, next_stage="qualifying")
objection_node      = _make_responder(OBJECTION_SYSTEM,     next_stage="handling_objection")
booking_node        = _make_responder(BOOKING_SYSTEM,       next_stage="booking")
off_topic_node      = _make_responder(OFF_TOPIC_SYSTEM,     next_stage="qualifying")
ending_node         = _make_responder(ENDING_SYSTEM,        next_stage="closed")


# ---- Conditional edge ----

def route_by_intent(state: ConversationState) -> str:
    """Pick the next node name based on classified intent + current stage."""
    intent = state.get("intent", "interested")
    stage = state.get("stage", "cold")

    if intent == "ending":
        return "ending_node"
    if intent == "off_topic":
        return "off_topic_node"
    if intent == "ready_to_book":
        return "booking_node"
    if intent == "objecting":
        return "objection_node"
    if intent == "greeting" and stage == "cold":
        return "greeting_node"
    return "qualification_node"
