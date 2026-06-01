"""
Streamlit chat UI.

Run:
    streamlit run app.py

Each browser session corresponds to one conversation thread (`thread_id`).
LangGraph's checkpointer keeps state per thread, so refresh = same chat,
sidebar reset button = new chat.
"""

from __future__ import annotations

import json
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from config import settings
from graph import build_graph, empty_state


# -------- page setup --------

st.set_page_config(
    page_title="KeaBot - Lead Capture Agent",
    page_icon="🟢",
    layout="centered",
)

st.title("🟢 KeaBot")
st.caption("LangGraph + Pydantic + LangSmith demo &mdash; lead-capture chatbot for KeaBuilder")


# -------- one-time setup --------

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"chat-{uuid.uuid4().hex[:8]}"

if "init_state" not in st.session_state:
    st.session_state.init_state = empty_state()


# -------- sidebar --------

with st.sidebar:
    st.subheader("Run info")
    st.write(f"**Thread:** `{st.session_state.thread_id}`")
    st.write(f"**LLM:** {'Groq (' + settings.primary_model + ')' if settings.has_llm else 'stub mode (no key)'}")
    st.write(f"**LangSmith:** {'on' if settings.langsmith_enabled else 'off'}")

    if st.button("New conversation", use_container_width=True):
        st.session_state.thread_id = f"chat-{uuid.uuid4().hex[:8]}"
        st.session_state.init_state = empty_state()
        st.rerun()

    st.divider()

    st.subheader("Lead info (live)")
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    snapshot = st.session_state.graph.get_state(cfg)
    state = snapshot.values if snapshot and snapshot.values else st.session_state.init_state

    lead_info = state.get("lead_info", {}) or {}
    if lead_info:
        st.json(lead_info)
    else:
        st.caption("No lead info captured yet.")

    st.subheader("Run stats")
    st.write(f"Stage: `{state.get('stage', 'cold')}`")
    st.write(f"Turn count: `{state.get('turn_count', 0)}`")
    st.write(f"Total tokens: `{state.get('total_tokens', 0)}`")
    last_intent = state.get("intent", "-")
    last_conf = state.get("intent_confidence", 0.0)
    st.write(f"Last intent: `{last_intent}` (conf {last_conf:.2f})")


# -------- render history --------

cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
snapshot = st.session_state.graph.get_state(cfg)
history = snapshot.values.get("messages", []) if snapshot and snapshot.values else []

for msg in history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)


# -------- handle input --------

# Show a turn-cap warning once we hit MAX_TURNS.
turns_so_far = (snapshot.values.get("turn_count", 0) if snapshot and snapshot.values else 0)
at_cap = turns_so_far >= settings.max_turns

if at_cap:
    st.warning(
        f"Conversation reached the {settings.max_turns}-turn limit. "
        "Click 'New conversation' to start a fresh thread."
    )

if user_input := st.chat_input("Say hi to KeaBot...", disabled=at_cap):
    new_msg = HumanMessage(content=user_input)

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            base = (
                snapshot.values
                if snapshot and snapshot.values
                else st.session_state.init_state
            )
            invoke_input = dict(base)
            invoke_input["messages"] = [new_msg]
            result = st.session_state.graph.invoke(invoke_input, config=cfg)

        st.markdown(result.get("response", ""))

    st.rerun()


# -------- footer --------

st.divider()
with st.expander("Why this design?"):
    st.markdown(
        """\
- **LangGraph state machine** explicitly models conversation stages (cold,
  qualifying, handling objection, booking, off-topic, ending). The classifier
  picks the intent; the router maps intent + stage to the next node.
- **Pydantic-validated structured output** for the classifier means we either
  get clean intent + extracted lead fields, or the call fails loudly and we
  retry. No "best effort" string parsing.
- **Cost controls**: cheap model for classification, primary model only for
  user-facing replies. Fallback to the cheap model if the primary fails.
  `MAX_RESPONSE_TOKENS` and `MAX_TURNS` cap spend per conversation.
- **LangSmith** picks up traces automatically when `LANGCHAIN_API_KEY` is set.
"""
    )

with st.expander("Export lead JSON"):
    if lead_info:
        st.code(json.dumps(lead_info, indent=2), language="json")
    else:
        st.caption("Once info is extracted, it'll appear here as CRM-ready JSON.")
