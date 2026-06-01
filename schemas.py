"""
Pydantic schemas + LangGraph state.

Why this matters:
- Structured output is the single biggest reliability lever for LLM apps.
  Pydantic validation either succeeds (and we have CRM-ready JSON) or fails
  loudly so we can retry with the fallback model.
- Keeping the state shape in one place makes the graph easy to reason about.
"""

from __future__ import annotations

from typing import Annotated, List, Literal, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ---------- Public-facing structured output ----------

Intent = Literal[
    "greeting",          # first contact / pleasantries
    "interested",        # generally engaged, share more details
    "objecting",         # raising concerns (price, timing, fit)
    "ready_to_book",     # explicit booking signal
    "off_topic",         # unrelated query, deflect
    "ending",            # closing the conversation
]

Stage = Literal["cold", "qualifying", "handling_objection", "booking", "closed"]


class LeadInfo(BaseModel):
    """CRM-shaped lead record. Fields fill in across turns; null = unknown."""

    name: Optional[str] = Field(None, description="Lead's full name")
    email: Optional[str] = Field(None, description="Lead's email")
    phone: Optional[str] = Field(None, description="Lead's phone number")
    company: Optional[str] = Field(None, description="Lead's company")
    role: Optional[str] = Field(None, description="Lead's role / title")
    business_type: Optional[str] = Field(
        None,
        description="What the lead's company does (e.g. 'real estate agent', 'plumber').",
    )
    pain_point: Optional[str] = Field(
        None, description="The problem the lead wants to solve."
    )
    budget_range: Optional[str] = Field(
        None, description="Budget signal if mentioned (e.g. 'under $500/mo')."
    )
    timeline: Optional[str] = Field(
        None, description="When they want to start (e.g. 'this week', 'next quarter')."
    )
    notes: Optional[str] = Field(
        None, description="Free-form notes or important context."
    )


class IntentClassification(BaseModel):
    """Output of the classifier node, validated by Pydantic."""

    intent: Intent = Field(description="The user's primary intent for this turn.")
    confidence: float = Field(
        ge=0.0, le=1.0, description="Self-reported confidence 0-1."
    )
    extracted_info: LeadInfo = Field(
        default_factory=LeadInfo,
        description="Any new lead info present in the latest user message.",
    )
    rationale: str = Field(
        default="",
        description="One short sentence explaining the intent choice (for tracing).",
    )


# ---------- LangGraph state ----------

class ConversationState(TypedDict, total=False):
    """The full state passed through the graph.

    `messages` uses LangGraph's add_messages reducer so any node that returns
    {"messages": [new_msg]} appends rather than overwrites. Other fields are
    overwritten on each node return (last write wins).
    """

    messages: Annotated[List[BaseMessage], add_messages]
    stage: Stage
    lead_info: dict  # serialized LeadInfo
    intent: Intent
    intent_confidence: float
    intent_rationale: str
    response: str
    turn_count: int
    total_tokens: int
