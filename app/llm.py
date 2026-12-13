"""Model access: Groq (gpt-oss-120b) first, Gemini 2.5 Flash as the fallback.

Two failure cases are covered for every call:
  * the provider errors (rate limit, outage)       -> .with_retry, then Gemini
  * the model returns output that fails the schema -> same path: the Pydantic
    parse error is an exception, so it triggers the retry and then the fallback
"""

from __future__ import annotations

import threading
from collections import Counter
from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app import config


@lru_cache
def _models() -> list[BaseChatModel]:
    models: list[BaseChatModel] = []
    if config.GROQ_API_KEY:
        models.append(ChatGroq(model=config.GROQ_MODEL, temperature=0, max_retries=1, timeout=90))
    if config.GEMINI_API_KEY:
        models.append(ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0, max_retries=1, timeout=120))
    if not models:
        raise RuntimeError("Set GROQ_API_KEY and/or GEMINI_API_KEY in .env")
    return models


# Successful calls per (run, model), so a brief can say when the fallback answered.
# Keyed by the LangGraph thread_id, which LangGraph passes down to every runnable a node
# invokes, so two runs on one server never mix their counts.
USAGE: Counter = Counter()
_LOCK = threading.Lock()


def _name(model: BaseChatModel) -> str:
    return "groq:" + config.GROQ_MODEL if isinstance(model, ChatGroq) else "gemini:" + config.GEMINI_MODEL


def _tracked(name: str, runnable: Runnable) -> Runnable:
    def call(x, config=None):
        out = runnable.invoke(x, config)
        thread = ((config or {}).get("configurable") or {}).get("thread_id", "unknown")
        with _LOCK:
            USAGE[(thread, name)] += 1
        return out

    return RunnableLambda(call, name=name)


def _chain(pairs: list[tuple[BaseChatModel, Runnable]]) -> Runnable:
    tracked = [_tracked(_name(m), r) for m, r in pairs]
    # Earlier models fail fast so the fallback takes over quickly. The last model has
    # nothing behind it, so it waits out per-minute rate limits: 5s, 10s, 20s, 30s (~65s).
    *early, last = tracked
    early = [r.with_retry(stop_after_attempt=2) for r in early]
    last = last.with_retry(
        stop_after_attempt=5, wait_exponential_jitter=True, exponential_jitter_params={"initial": 5, "max": 30}
    )
    first, *rest = [*early, last]
    return first.with_fallbacks(rest) if rest else first


def usage_for(thread_id: str, *, clear: bool = True) -> dict[str, int]:
    """Model calls made by one run (thread). Cleared once read, so the counter doesn't grow."""
    with _LOCK:
        out = {name: c for (t, name), c in USAGE.items() if t == thread_id}
        if clear:
            for name in out:
                del USAGE[(thread_id, name)]
    return out


def structured(schema) -> Runnable:
    """A runnable that returns an instance of the Pydantic `schema`."""
    return _chain([(m, m.with_structured_output(schema)) for m in _models()])


def with_tools(tools: list) -> Runnable:
    """A runnable whose AIMessage may contain tool calls for `tools`."""
    return _chain([(m, m.bind_tools(tools)) for m in _models()])
