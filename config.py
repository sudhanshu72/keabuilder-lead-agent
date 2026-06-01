"""
Configuration & runtime settings.

All env-var loading happens here. Importing other modules first triggers a
single dotenv load, so they can rely on os.environ being populated.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int(env_var: str, default: int) -> int:
    raw = os.environ.get(env_var)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    primary_model: str
    fallback_model: str
    max_response_tokens: int
    max_turns: int
    langsmith_enabled: bool
    langsmith_project: str

    @property
    def has_llm(self) -> bool:
        """True if a real Groq key is configured. False -> demo / dry-run mode."""
        return bool(self.groq_api_key) and not self.groq_api_key.startswith("your-")


def load_settings() -> Settings:
    groq_key = os.environ.get("GROQ_API_KEY")
    return Settings(
        groq_api_key=groq_key,
        primary_model=os.environ.get("PRIMARY_MODEL", "llama-3.3-70b-versatile"),
        fallback_model=os.environ.get("FALLBACK_MODEL", "llama-3.1-8b-instant"),
        max_response_tokens=_int("MAX_RESPONSE_TOKENS", 400),
        max_turns=_int("MAX_TURNS", 20),
        langsmith_enabled=bool(os.environ.get("LANGCHAIN_API_KEY"))
        and os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true",
        langsmith_project=os.environ.get("LANGCHAIN_PROJECT", "keabuilder-lead-agent"),
    )


settings = load_settings()
