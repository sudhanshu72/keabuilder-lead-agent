"""
CLI driver for quick smoke-testing without spinning up Streamlit.

Usage:
    python demo_cli.py
    python demo_cli.py --thread my-thread

Type messages, press Enter. Use /quit, /reset, or /state.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from langchain_core.messages import HumanMessage

from config import settings
from graph import build_graph, empty_state, log_settings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", default="cli-thread", help="Conversation thread ID.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    log_settings()

    graph = build_graph()
    cfg = {"configurable": {"thread_id": args.thread}}

    print()
    print("KeaBot CLI demo. /quit  /reset  /state")
    print(f"LLM: {'Groq ' + settings.primary_model if settings.has_llm else 'stub mode'}")
    print()

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not text:
            continue
        if text in ("/quit", "/exit"):
            return 0
        if text == "/reset":
            args.thread = args.thread + "-r"
            cfg = {"configurable": {"thread_id": args.thread}}
            print("(reset to a new thread)")
            continue
        if text == "/state":
            snap = graph.get_state(cfg)
            if not snap or not snap.values:
                print("(no state yet)")
                continue
            print(json.dumps(
                {
                    "stage": snap.values.get("stage"),
                    "turn_count": snap.values.get("turn_count"),
                    "total_tokens": snap.values.get("total_tokens"),
                    "intent": snap.values.get("intent"),
                    "lead_info": snap.values.get("lead_info"),
                },
                indent=2,
            ))
            continue

        snap = graph.get_state(cfg)
        base = snap.values if snap and snap.values else empty_state()
        invoke_input = dict(base)
        invoke_input["messages"] = [HumanMessage(content=text)]

        result = graph.invoke(invoke_input, config=cfg)
        print(f"bot> {result.get('response', '')}")
        print()


if __name__ == "__main__":
    sys.exit(main())
