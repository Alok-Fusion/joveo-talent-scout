"""Shared run logic for the web server and the CLI.

One compiled graph per process, with a MemorySaver checkpointer (so a paused run
resumes on the same thread_id) and an InMemoryStore (preferences across runs).
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

from langgraph.types import Command

from app.graph import build_graph

GRAPH = build_graph()


def _cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def describe(node: str, update: dict | None) -> str:
    """One human-readable progress line per finished node."""
    u = update or {}
    if node == "intake":
        r = u.get("request")
        where = f"{r.role} in {r.location}" if r else "the request"
        return f"Understood {where}: " + (
            "clear, planning the search"
            if u.get("is_clear")
            else f"needs {len(u.get('pending_questions', []))} clarifying question(s)"
        )
    if node == "clarify":
        return "Answers recorded, re-reading the request"
    if node == "plan_search":
        p = u.get("plan")
        return f"Search plan: {', '.join(p.title_variants)} in {p.location} ({p.date_posted})" if p else "Planned"
    if node == "review_plan":
        return "Plan feedback received, re-planning" if u.get("plan_feedback") else "Plan approved"
    if node == "fetch":
        lines = []
        for s in u.get("search_log", []):
            line = f"'{s['query']}': {s['returned']} postings" + (" (cached)" if s["cached"] else "")
            if s.get("error"):
                line += f" [error handled: {s['error']}]"
            lines.append(line)
        return (
            f"Fetch round {u.get('fetch_rounds')}: {'; '.join(lines) or 'no new searches'} -> "
            f"{len(u.get('postings', []))} unique, {u.get('relevant_count', 0)} relevant by title"
        )
    if node == "broaden":
        return (u.get("broaden_notes") or ["Broadening the search"])[0]
    if node == "analyse_batch":
        if u.get("batch_errors"):
            return f"Batch failed (handled): {u['batch_errors'][0]}"
        return f"Analysed a batch of {len(u.get('batch_results', []))} postings"
    if node == "merge_stats":
        s = u.get("stats", {})
        return (
            f"Computed stats: {s.get('postings_relevant', 0)} relevant postings, "
            f"{s.get('salary', {}).get('postings_with_pay', 0)} with pay"
        )
    if node == "write_brief":
        return "Brief written"
    return node


def _explain(exc: Exception) -> str:
    """Readable error. with_fallbacks re-raises the PRIMARY model's error after every model failed."""
    text = f"{type(exc).__name__}: {exc}"
    if "429" in text or "RateLimit" in text or "RESOURCE_EXHAUSTED" in text:
        return (
            "Every model is rate-limited right now (Groq first, then the Gemini fallback): the free-tier "
            "quota is used up. Wait a few minutes or use other API keys; the run's state is kept. "
            f"Detail: {text[:200]}"
        )
    return text


def stream_run(
    *,
    thread_id: str | None = None,
    request: str | None = None,
    user_id: str = "default",
    review_plan: bool = False,
    resume: Any = None,
) -> Iterator[dict]:
    """Start (request=...) or resume (resume=...) a run. Yields event dicts:

    {"type": "thread", "thread_id"}          first, always
    {"type": "progress", "node", "message"}  after each node
    {"type": "interrupt", "kind", ...}       the run paused for the user
    {"type": "done", "brief", "markdown"}    finished
    {"type": "error", "message"}             unexpected failure (run state is kept)
    """
    thread_id = thread_id or str(uuid.uuid4())
    yield {"type": "thread", "thread_id": thread_id}
    if resume is not None:
        payload: Any = Command(resume=resume)
    else:
        payload = {"raw_request": request, "user_id": user_id, "review_plan": review_plan}
    try:
        for chunk in GRAPH.stream(payload, _cfg(thread_id), stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    continue
                yield {"type": "progress", "node": node, "message": describe(node, update)}
    except Exception as exc:  # keep the server alive and tell the user
        yield {"type": "error", "message": _explain(exc)}
        return

    state = GRAPH.get_state(_cfg(thread_id))
    if state.interrupts:
        yield {"type": "interrupt", **state.interrupts[0].value}
        return
    values = state.values
    yield {"type": "done", "brief": values["brief"].model_dump(mode="json"), "markdown": values["brief_markdown"]}


def final_state(thread_id: str) -> dict:
    return GRAPH.get_state(_cfg(thread_id)).values
