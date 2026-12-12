"""LangChain tools bound to the model in the fetch step.

`search_jobs` uses response_format="content_and_artifact":
  * content  -> a short text summary the LLM reads to decide its next call
  * artifact -> the full list of Posting dicts, which the graph collects into state
So the model steers the search without 100 job descriptions flooding its context.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

from langchain_core.tools import tool

from app import jobs_api


@tool(response_format="content_and_artifact")
def search_jobs(
    query: str,
    country: str,
    date_posted: Literal["today", "3days", "week", "month", "all"] = "month",
    num_pages: int = 1,
    remote_only: bool = False,
) -> tuple[str, dict]:
    """Search live job postings (Google for Jobs via JSearch).

    Args:
        query: Job title plus location in plain words, e.g. "data analyst in Bangalore"
            or "software engineer in Austin, Texas". One title variant per call.
        country: ISO 3166-1 alpha-2 country code of the location, e.g. "in", "us", "gb".
        date_posted: How recent the postings must be. Prefer "month"; use "all" only
            when broadening a search that found too few postings.
        num_pages: Pages to fetch, 1-3. Each page is up to 10 postings and costs one
            API credit, so use 1 for narrow variants and 2-3 for the main title.
        remote_only: Only remote / work-from-home postings.
    """
    try:
        postings, meta = jobs_api.search(query, country, date_posted, num_pages, remote_only)
    except jobs_api.JobsAPIError as exc:
        return (
            f"ERROR for '{query}': {exc}. Do not retry this exact query.",
            {"query": query, "postings": [], "error": str(exc), "credits": 0, "cached": False},
        )

    employers = Counter(p.employer for p in postings).most_common(3)
    titles = sorted({p.title for p in postings})[:5]
    summary = (
        f"'{query}' ({country}, {date_posted}): {len(postings)} postings"
        f"{' [cached]' if meta['cached'] else ''}. "
        f"Sample titles: {titles}. Top employers: {[e for e, _ in employers]}."
    )
    return summary, {
        "query": query,
        "postings": [p.model_dump(mode="json") for p in postings],
        "error": None,
        **meta,
    }


TOOLS = [search_jobs]
