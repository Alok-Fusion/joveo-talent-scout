r"""The Talent Market Scout graph.

    START -> intake --(clear?)--no--> clarify [PAUSE] --> intake
                     \--yes--> plan_search --(review?)--> review_plan [PAUSE]
                                     |                       |  (feedback -> plan_search)
                                     v                       v
                                   fetch <-------------------+
                                     |
                         (enough postings?)--no, retries left--> broaden --> fetch
                                     |
                                yes / retries used up
                                     v
                         fan_out --Send--> analyse_batch x N (parallel)
                                     v
                                merge_stats --> write_brief --> END

Routing decisions live in the `route_*` functions wired as conditional edges, so
every branch is visible in the compiled graph, not hidden inside node code.
"""

from __future__ import annotations

import json
import uuid

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import interrupt

from app import config, prompts
from app.analysis import analyse_batch, fan_out, merge_stats, write_brief
from app.llm import structured, usage_snapshot, with_tools
from app.postings import Posting, dedupe, is_relevant
from app.schemas import IntakeAssessment, SearchPlan
from app.state import ScoutState
from app.tools import search_jobs

MAX_CLARIFY_ROUNDS = 2

# Our Pydantic models are stored in checkpoints; allow-list them explicitly.
SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[
        ("app.schemas", n)
        for n in (
            "HiringRequest",
            "SearchPlan",
            "IntakeAssessment",
            "MarketBrief",
            "MarketBriefDraft",
            "QA",
            "Insight",
            "Recommendations",
            "HiringOutlook",
            "RunNotes",
            "BatchAnalysis",
            "PostingFacts",
            "SalaryMention",
        )
    ]
    + [("app.postings", "Posting")]
)
PREFS_NS = "preferences"  # Store namespace: (PREFS_NS, user_id) -> {"currency": ...}


# ---------------------------------------------------------------- helpers
def _prefs(store: BaseStore | None, user_id: str) -> dict:
    if not store:
        return {}
    item = store.get((PREFS_NS, user_id), "defaults")
    return item.value if item else {}


def _tried(state: ScoutState) -> list[str]:
    return [f"{s['query']} ({s['date_posted']})" for s in state.get("search_log", [])]


# ---------------------------------------------------------------- nodes
def intake(state: ScoutState, *, store: BaseStore) -> dict:
    """Normalise the request and decide whether it is clear enough to search."""
    # First pass of a run: remember the model-call counters, so the brief can report
    # which model(s) answered during this run.
    start = {} if state.get("llm_usage_start") is not None else {"llm_usage_start": usage_snapshot()}
    rounds = state.get("clarify_rounds", 0)
    result: IntakeAssessment = structured(IntakeAssessment).invoke(
        prompts.INTAKE.format(
            raw_request=state["raw_request"],
            qa=json.dumps(state.get("qa", [])) or "none",
            prefs=json.dumps(_prefs(store, state.get("user_id", "default"))) or "none",
            rounds=rounds,
            max_rounds=MAX_CLARIFY_ROUNDS,
        )
    )
    # Guard in code, not only in the prompt: never loop past the round limit,
    # and never pause without a question to show.
    is_clear = result.is_clear or rounds >= MAX_CLARIFY_ROUNDS or not result.questions
    update = {
        "request": result.request,
        "is_clear": is_clear,
        "pending_questions": [] if is_clear else result.questions[:3],
        **start,
    }
    if is_clear:  # record assumptions once, on the final intake pass
        update["assumptions"] = result.assumptions
        update["stated_currency"] = result.stated_currency
    return update


def clarify(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP #1. Pause, show the questions, resume with the answers.

    interrupt() saves the run in the checkpointer and returns control to the
    caller. The caller resumes with Command(resume=answers) on the same thread_id;
    this node then re-runs from the top and interrupt() returns those answers.
    """
    questions = state["pending_questions"]
    answers = interrupt({"kind": "clarify", "questions": questions, "request": state["raw_request"]})

    if isinstance(answers, dict):
        answers = [answers.get(q, "") for q in questions]
    if isinstance(answers, str):  # one free-text reply covering all questions
        qa = [{"question": " / ".join(questions), "answer": answers.strip()}]
    else:
        qa = [{"question": q, "answer": str(a).strip()} for q, a in zip(questions, answers, strict=False)]
    return {"qa": qa, "clarify_rounds": state.get("clarify_rounds", 0) + 1, "pending_questions": []}


def plan_search(state: ScoutState) -> dict:
    """Draft (or re-draft after user feedback) the search plan."""
    plan: SearchPlan = structured(SearchPlan).invoke(
        prompts.PLAN.format(
            request=state["request"].model_dump_json(),
            feedback=state.get("plan_feedback") or "none",
        )
    )
    return {"plan": plan, "plan_feedback": None}


def review_plan(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP #2 (optional). The user approves, edits, or comments on the plan.

    Resume values accepted:
      "approve" / {"action": "approve"}
      {"action": "edit", "plan": {...fields to change...}}  -> applied directly
      any other text / {"action": "feedback", "text": ...}  -> re-plan with that feedback
    """
    reply = interrupt({"kind": "review_plan", "plan": state["plan"].model_dump()})
    if isinstance(reply, str):
        reply = (
            {"action": "approve"}
            if reply.strip().lower() in {"", "ok", "yes", "approve", "y"}
            else {"action": "feedback", "text": reply}
        )
    action = reply.get("action", "approve")
    if action == "edit":
        merged = {**state["plan"].model_dump(), **(reply.get("plan") or {})}
        return {"plan": SearchPlan(**merged), "plan_feedback": None}
    if action == "feedback" and reply.get("text"):
        return {"plan_feedback": reply["text"]}
    return {"plan_feedback": None}


MAX_TOOL_TURNS = 6  # model turns per fetch round (each turn may hold one or more tool calls)


def fetch(state: ScoutState) -> dict:
    """A small tool-calling loop: the model calls search_jobs, reads each result summary,
    and decides whether to search another title or stop.

    A loop (not one batch of calls) because some models, including gpt-oss on Groq,
    emit only one tool call per turn. The code still owns the guard rails: the plan's
    country/recency, no repeated query, and the API credit budget.
    """
    plan = state["plan"]
    rnd = state.get("fetch_rounds", 0) + 1
    credits_used = state.get("credits_used", 0)
    tried = {(s["query"].lower(), s["date_posted"]) for s in state.get("search_log", [])}
    postings: list[Posting] = list(state.get("postings", []))
    log, errors, dropped = [], [], state.get("duplicates_dropped", 0)

    def untried() -> list[str]:
        return [t for t in plan.title_variants if (f"{t} in {plan.location}".lower(), plan.date_posted) not in tried]

    def relevant_now() -> int:
        return sum(is_relevant(p.title, plan.title_variants) for p in postings)

    def run_call(call: dict) -> str:
        """Execute one tool call under the guard rails; return the text the model sees."""
        nonlocal postings, credits_used, dropped
        args = dict(call.get("args") or {})
        # The plan owns country/recency/remote so every call in a round is comparable;
        # the model owns the query wording and page counts.
        args.update(country=plan.country_code, date_posted=plan.date_posted, remote_only=plan.remote_only)
        key = (str(args.get("query", "")).lower(), plan.date_posted)
        if key in tried:
            return f"Skipped: '{args.get('query')}' was already searched with these settings."
        left = config.MAX_API_CALLS_PER_RUN - credits_used
        if left <= 0:
            return "Skipped: the API credit budget for this run is used up. Stop searching."
        args["num_pages"] = max(1, min(int(args.get("num_pages") or 1), left))
        msg = search_jobs.invoke(
            {"type": "tool_call", "id": call.get("id") or str(uuid.uuid4()), "name": "search_jobs", "args": args}
        )
        art = msg.artifact
        tried.add(key)
        credits_used += art.get("credits", 0)
        new = [Posting(**p) for p in art["postings"]]
        postings, d = dedupe(postings, new)
        dropped += d
        log.append(
            {
                "round": rnd,
                "query": args["query"],
                "date_posted": plan.date_posted,
                "pages": args["num_pages"],
                "returned": len(new),
                "new_unique": len(new) - d,
                "cached": art.get("cached", False),
                "error": art.get("error"),
            }
        )
        if art.get("error"):
            errors.append(f"search '{args['query']}': {art['error']}")
        return (
            f"{msg.content} {len(new) - d} were new. Unique relevant so far: {relevant_now()}. "
            f"Credits left: {config.MAX_API_CALLS_PER_RUN - credits_used}. Not yet searched: {untried() or 'none'}."
        )

    model = with_tools([search_jobs])
    messages: list = [
        HumanMessage(
            prompts.FETCH.format(
                plan=plan.model_dump_json(),
                round=rnd,
                tried=_tried(state) or "nothing yet",
                untried=untried() or "none",
                relevant=relevant_now(),
                target=plan.target_postings,
                credits_left=config.MAX_API_CALLS_PER_RUN - credits_used,
            )
        )
    ]
    for turn in range(MAX_TOOL_TURNS):
        ai = model.invoke(messages)
        calls = [c for c in ai.tool_calls if c["name"] == "search_jobs"]
        if not calls:
            if turn == 0:  # the model never called the tool: fall back to the plan
                for i, t in enumerate(untried()):
                    run_call({"args": {"query": f"{t} in {plan.location}", "num_pages": 2 if i == 0 else 1}})
            break
        messages.append(ai)
        messages += [ToolMessage(run_call(c), tool_call_id=c["id"]) for c in calls]
        if credits_used >= config.MAX_API_CALLS_PER_RUN or relevant_now() >= plan.target_postings:
            break

    return {
        "postings": postings,
        "relevant_count": relevant_now(),
        "fetch_rounds": rnd,
        "credits_used": credits_used,
        "duplicates_dropped": dropped,
        "search_log": log,
        "api_errors": errors,
    }


def broaden(state: ScoutState) -> dict:
    """Too few postings: widen the plan (recency, titles, then geography)."""
    old = state["plan"]
    retry = state.get("fetch_rounds", 1)  # after fetch round 1 this is retry 1
    new: SearchPlan = structured(SearchPlan).invoke(
        prompts.BROADEN.format(
            request=state["request"].model_dump_json(),
            plan=old.model_dump_json(),
            tried=_tried(state),
            relevant=state.get("relevant_count", 0),
            min_postings=config.MIN_POSTINGS,
            retry=retry,
            max_retries=config.MAX_BROADEN_RETRIES,
        )
    )
    # Keep earlier titles so postings already found stay "relevant".
    titles = list(dict.fromkeys(old.title_variants + new.title_variants))[:6]
    new = new.model_copy(update={"title_variants": titles})
    note = (
        f"Retry {retry}: only {state.get('relevant_count', 0)} relevant postings; "
        f"broadened to {new.location}, titles {titles}, date_posted={new.date_posted}. {new.rationale}"
    )
    return {"plan": new, "broaden_notes": [note]}


# ---------------------------------------------------------------- routing
def route_after_intake(state: ScoutState) -> str:
    """Decision 1: request clear? no -> pause and ask; yes -> plan."""
    return "plan_search" if state["is_clear"] else "clarify"


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("review_plan") else "fetch"


def route_after_review(state: ScoutState) -> str:
    return "plan_search" if state.get("plan_feedback") else "fetch"


def route_after_fetch(state: ScoutState):
    """Decision 2: enough relevant postings? no -> broaden (max 2 retries) and fetch again.
    yes (or retries used up) -> fan out to parallel analysis batches."""
    if state.get("relevant_count", 0) < config.MIN_POSTINGS:
        retries_used = state.get("fetch_rounds", 1) - 1
        budget_left = state.get("credits_used", 0) < config.MAX_API_CALLS_PER_RUN
        if retries_used < config.MAX_BROADEN_RETRIES and budget_left:
            return "broaden"
    return fan_out(state)  # continue with what we have; the brief says if it is thin


# ---------------------------------------------------------------- build
def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    g.add_node("intake", intake)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("review_plan", review_plan)
    g.add_node("fetch", fetch)
    g.add_node("broaden", broaden)
    g.add_node("analyse_batch", analyse_batch)
    g.add_node("merge_stats", merge_stats)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, ["clarify", "plan_search"])
    g.add_edge("clarify", "intake")
    g.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "fetch"])
    g.add_conditional_edges("review_plan", route_after_review, ["plan_search", "fetch"])
    g.add_conditional_edges("fetch", route_after_fetch, ["broaden", "analyse_batch", "merge_stats"])
    g.add_edge("broaden", "fetch")
    g.add_edge("analyse_batch", "merge_stats")  # waits for every parallel batch
    g.add_edge("merge_stats", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(serde=SERDE), store=store or InMemoryStore())
