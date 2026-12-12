"""Model access: Groq (gpt-oss-120b) first, Gemini 2.5 Flash as the fallback.

Two failure cases are covered for every call:
  * the provider errors (rate limit, outage)       -> .with_retry, then Gemini
  * the model returns output that fails the schema -> same path: the Pydantic
    parse error is an exception, so it triggers the retry and then the fallback
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app import config


@lru_cache
def _models() -> list[BaseChatModel]:
    models: list[BaseChatModel] = []
    if config.GROQ_API_KEY:
        models.append(ChatGroq(model=config.GROQ_MODEL, temperature=0, max_retries=1, timeout=90))
    if config.GEMINI_API_KEY:
        models.append(
            ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0, max_retries=1, timeout=120)
        )
    if not models:
        raise RuntimeError("Set GROQ_API_KEY and/or GEMINI_API_KEY in .env")
    return models


def _chain(runnables: list[Runnable]) -> Runnable:
    first, *rest = [r.with_retry(stop_after_attempt=2) for r in runnables]
    return first.with_fallbacks(rest) if rest else first


def structured(schema) -> Runnable:
    """A runnable that returns an instance of the Pydantic `schema`."""
    return _chain([m.with_structured_output(schema) for m in _models()])


def with_tools(tools: list) -> Runnable:
    """A runnable whose AIMessage may contain tool calls for `tools`."""
    return _chain([m.bind_tools(tools) for m in _models()])
