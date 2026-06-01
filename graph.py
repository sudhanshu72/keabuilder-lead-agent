"""
LangGraph assembly + checkpointing.

The graph topology:

         START
            |
            v
    classify_intent
            |
    (conditional on intent + stage)
        /   |   |   |   |   \
greeting qual obj booking off_topic ending
        \\__|___|___|___|___/
            |
            v
           END

Each turn is a single START -> ... -> END run; per-conversation memory is
provided by the checkpointer keyed on a thread_id (the conversation ID).
"""

from __future__ import annotations

import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from config import settings
from nodes import (
    booking_node,
    classify_intent,
    ending_node,
    greeting_node,
    objection_node,
    off_topic_node,
    qualification_node,
    route_by_intent,
)
from schemas import ConversationState

log = logging.getLogger(__name__)


def build_graph(checkpointer=None):
    """Build and compile the graph. A MemorySaver checkpointer is used by default."""
    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = StateGraph(ConversationState)

    graph.add_node("classify_intent",   classify_intent)
    graph.add_node("greeting_node",     greeting_node)
    graph.add_node("qualification_node", qualification_node)
    graph.add_node("objection_node",    objection_node)
    graph.add_node("booking_node",      booking_node)
    graph.add_node("off_topic_node",    off_topic_node)
    graph.add_node("ending_node",       ending_node)

    graph.add_edge(START, "classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "greeting_node":      "greeting_node",
            "qualification_node": "qualification_node",
            "objection_node":     "objection_node",
            "booking_node":       "booking_node",
            "off_topic_node":     "off_topic_node",
            "ending_node":        "ending_node",
        },
    )

    for node in (
        "greeting_node",
        "qualification_node",
        "objection_node",
        "booking_node",
        "off_topic_node",
        "ending_node",
    ):
        graph.add_edge(node, END)

    return graph.compile(checkpointer=checkpointer)


def empty_state() -> ConversationState:
    """Initial state for a new conversation."""
    return ConversationState(
        messages=[],
        stage="cold",
        lead_info={},
        intent="greeting",
        intent_confidence=0.0,
        intent_rationale="",
        response="",
        turn_count=0,
        total_tokens=0,
    )


def log_settings() -> None:
    """Emit a one-time summary so reviewers can see what's wired up."""
    log.info("LLM enabled: %s", settings.has_llm)
    log.info("Primary model: %s", settings.primary_model)
    log.info("Fallback model: %s", settings.fallback_model)
    log.info(
        "LangSmith tracing: %s (project=%s)",
        settings.langsmith_enabled,
        settings.langsmith_project,
    )
