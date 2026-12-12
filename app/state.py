"""The typed graph state. Every node reads from it and returns a partial update.

Fields with `Annotated[list, operator.add]` are append-only logs: a node returns
only its new items and LangGraph concatenates them (also across parallel
branches). All other fields are overwritten by the last node that sets them.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from app.postings import Posting
from app.schemas import HiringRequest, SearchPlan


class ScoutState(TypedDict, total=False):
    # --- input ------------------------------------------------------------
    raw_request: str           # what the user typed, e.g. "Engineer, Texas"
    user_id: str               # key for long-term preferences in the Store
    review_plan: bool          # True -> pause so the user can approve/edit the plan

    # --- intake + clarification (human-in-the-loop #1) -----------------------
    request: HiringRequest      # normalised request, refined after each answer
    is_clear: bool              # intake's verdict; drives the clarify-or-skip edge
    pending_questions: list[str]  # questions waiting for the user (1-3)
    clarify_rounds: int         # how many times we've paused to ask (max 2)
    qa: Annotated[list[dict], operator.add]          # [{"question", "answer"}], for run notes
    assumptions: Annotated[list[str], operator.add]  # defaults the agent chose
    stated_currency: str | None  # currency the user explicitly asked for -> saved to the Store

    # --- plan (human-in-the-loop #2) ---------------------------------------
    plan: SearchPlan
    plan_feedback: str | None   # user's edit request; set -> re-plan, None -> fetch

    # --- fetching ------------------------------------------------------------
    postings: list[Posting]     # unique postings (deduped across all searches)
    relevant_count: int         # postings whose title matches the role
    fetch_rounds: int           # 1 = first fetch; 2-3 = after broadening
    credits_used: int           # JSearch credits spent this run (budget guard)
    duplicates_dropped: int
    search_log: Annotated[list[dict], operator.add]  # every tool call: query, count, cached, error
    api_errors: Annotated[list[str], operator.add]
    broaden_notes: Annotated[list[str], operator.add]  # how each retry widened the search

    # --- analysis + brief (phase 4) -----------------------------------------
    batch_results: Annotated[list[dict], operator.add]  # PostingFacts dicts from all parallel batches
    batch_errors: Annotated[list[str], operator.add]
    stats: dict[str, Any]       # numbers computed in Python from the postings
    brief: Any                  # MarketBrief
    brief_markdown: str
