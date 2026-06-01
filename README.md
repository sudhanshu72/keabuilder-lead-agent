# KeaBuilder Lead-Capture Agent

A lead-capture chatbot for [KeaBuilder](https://keabuilder.com), built as a
**LangGraph state machine** with **Pydantic-validated structured outputs** and
**LangSmith** observability. Drives cold leads from greeting through
qualification, objection handling, and call booking.

> Originally written for the *Dream Reflection AI Engineer Assessment*. The
> original 24-hour version was a single-file prototype; this is the cleaned-up,
> production-shaped rewrite.

---

## What it demonstrates

- **Stateful agent** &mdash; explicit stages (`cold`, `qualifying`,
  `handling_objection`, `booking`, `closed`) modeled as LangGraph nodes with
  conditional routing.
- **Pydantic structured outputs** &mdash; intent classification + lead-info
  extraction validated against a Pydantic schema. CRM-ready JSON in, CRM-ready
  JSON out.
- **Per-conversation memory** &mdash; LangGraph `MemorySaver` checkpointer
  keyed on `thread_id`. Each browser tab in the Streamlit UI is its own
  conversation.
- **Cost controls** &mdash; cheap classifier + primary responder pattern,
  `MAX_RESPONSE_TOKENS`, `MAX_TURNS` cap. Primary failure falls back to the
  cheap model.
- **Prompt-level guardrails** &mdash; off-topic deflection, no invented
  pricing/features, no calendar URL hallucination.
- **LangSmith observability** &mdash; if `LANGCHAIN_API_KEY` is set, every
  graph run is auto-traced with token counts and per-node latency.

---

## Architecture

```
                 START
                   |
                   v
          classify_intent          (cheap model, structured output)
                   |
           route_by_intent
        /     |     |     |     \
greeting   qual    obj   book    off_topic / ending
        \\____|_____|_____|_____/
                   |
                   v
                  END
```

Every turn is a single START -> END run. Per-conversation continuity comes
from the checkpointer, not from passing big history blobs around.

### Why a state machine, not "one big system prompt"?

A monolithic prompt has to handle every situation in one shot, which makes
it long, fragile, and hard to A/B. Splitting into stages means each prompt
has one job and is short enough to stay reliable. The graph also makes the
flow inspectable: you can see exactly which node fired for any conversation.

### Why structured output?

Free-form LLM responses are great for the user-facing reply, but useless for
downstream automation. The classifier is forced to return a Pydantic-validated
JSON object (`IntentClassification` + `LeadInfo`), so we either get a clean
record we can hand to a CRM or the call fails loudly and we retry. No
heuristic string parsing.

---

## Project layout

```
.
├── app.py                # Streamlit chat UI
├── demo_cli.py           # CLI driver for smoke tests
├── graph.py              # LangGraph topology + checkpointing
├── nodes.py              # node functions (classifier + 6 responders)
├── prompts.py            # all system prompts in one place
├── schemas.py            # Pydantic models + LangGraph state TypedDict
├── config.py             # env-driven settings
├── requirements.txt
├── pyproject.toml        # pytest / ruff config
├── tests/
│   └── test_schemas.py   # Pydantic schema sanity tests
├── .env.example
└── .gitignore
```

---

## Quick start

```bash
git clone https://github.com/sudhanshu72/keabuilder-lead-agent.git
cd keabuilder-lead-agent

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

cp .env.example .env
# edit .env: at minimum set GROQ_API_KEY (free at console.groq.com)
```

### Run the chat UI

```bash
streamlit run app.py
```

### Run the CLI version

```bash
python demo_cli.py
# > you: hi
# > bot: Hi! I'm KeaBot...
# > you: /state          # shows current stage + lead_info JSON
# > you: /reset          # start a fresh conversation thread
# > you: /quit
```

### Run tests

```bash
pytest
```

---

## How a turn flows through the graph

1. **User message** lands in the Streamlit UI &rarr; appended to state.
2. **`classify_intent` node** calls the *cheap* (`fallback`) model with the
   conversation excerpt + the latest user message. Returns a Pydantic
   `IntentClassification` with `intent`, `confidence`, `extracted_info`,
   `rationale`.
3. **`route_by_intent`** picks the next node based on intent + current stage.
4. **Responder node** (one of `greeting`, `qualification`, `objection`,
   `booking`, `off_topic`, `ending`) calls the *primary* model with the
   stage-specific system prompt and the conversation history.
5. **State update**: AI response is appended to messages, stage advances,
   token count increments, lead_info merges with anything new the classifier
   extracted.
6. **Checkpointer** persists state under `thread_id`. On the next turn we
   pick up exactly where we left off.

---

## Cost & reliability controls

| Concern | Mitigation |
|---|---|
| Spend per turn | Cheap model for classification, primary only for replies |
| Spend per conversation | `MAX_RESPONSE_TOKENS` (default 400), `MAX_TURNS` (default 20) |
| Primary model failure | Single-retry fallback to the cheap model |
| Schema validation failure | One retry, then default-safe `IntentClassification` |
| Off-topic / jailbreak | Dedicated `off_topic_node` with deflection prompt |
| Hallucinated pricing / URLs | Stated in every prompt: do not invent |

---

## LangSmith tracing

Set both env vars to enable:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...
LANGCHAIN_PROJECT=keabuilder-lead-agent
```

Every `graph.invoke` call shows up in LangSmith with per-node latency, token
counts (in / out / total), the structured-output schema validation, and the
full message history. Useful for spotting which stage spends the most tokens
and which prompts trigger validation retries.

---

## Stub mode (no API key)

If `GROQ_API_KEY` isn't configured, the app runs in **stub mode** &mdash;
intent classification is rule-based and responses are static. Lets you click
through the graph and see state changes without burning tokens. Useful for
demos and CI.

---

## Limitations / next steps

- **Single-tenant.** Lead info lives only in checkpointer state. To productionize,
  swap `MemorySaver` for `SqliteSaver` or `PostgresSaver` and add a webhook-out
  step in the booking node.
- **No real CRM integration.** The booking node returns a placeholder calendar
  URL. Real version would call HubSpot / Salesforce / Calendly APIs.
- **English only.** Prompts are not internationalized.
- **No streaming.** Responses are returned in one shot. LangGraph supports
  streaming via `graph.astream`; the UI just doesn't wire it up yet.

---

## License

MIT &mdash; portfolio / educational use.
