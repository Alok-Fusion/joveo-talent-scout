"""JSearch (RapidAPI) client: one search call, with a disk cache, retries and clear errors.

Failure handling, in order:
  * 429 rate limit  -> wait (Retry-After header, else exponential backoff) and retry
  * 5xx / timeout   -> backoff and retry
  * still failing   -> raise JobsAPIError; the tool turns it into a message the
                       agent records in the brief's run notes instead of crashing
"""

from __future__ import annotations

import hashlib
import json
import time

import httpx

from app import config
from app.postings import Posting, from_jsearch

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3


class JobsAPIError(RuntimeError):
    """The jobs API could not be reached or refused the request."""


def _cache_path(params: dict):
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    return config.CACHE_DIR / f"jsearch_{key}.json"


def _request(params: dict) -> dict:
    if not config.RAPIDAPI_KEY:
        raise JobsAPIError("RAPIDAPI_KEY is not set in .env")
    headers = {"X-RapidAPI-Key": config.RAPIDAPI_KEY, "X-RapidAPI-Host": config.JSEARCH_HOST}
    last_error = "unknown error"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = httpx.get(config.JSEARCH_URL, params=params, headers=headers, timeout=45)
        except httpx.TimeoutException:
            last_error = "timeout"
        except httpx.HTTPError as exc:
            last_error = f"network error: {exc}"
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (401, 403):
                raise JobsAPIError(f"HTTP {resp.status_code}: key rejected or not subscribed to JSearch")
            last_error = f"HTTP {resp.status_code}: {resp.text[:150]}"
            if resp.status_code not in RETRY_STATUSES:
                raise JobsAPIError(last_error)
            if resp.status_code == 429 and resp.headers.get("Retry-After", "").isdigit():
                wait = min(int(resp.headers["Retry-After"]), 30)
                if attempt < MAX_ATTEMPTS:
                    time.sleep(wait)
                    continue
        if attempt < MAX_ATTEMPTS:
            time.sleep(2**attempt)  # 2s, 4s
    raise JobsAPIError(f"gave up after {MAX_ATTEMPTS} attempts ({last_error})")


def search(
    query: str,
    country: str,
    date_posted: str = "month",
    num_pages: int = 1,
    remote_only: bool = False,
) -> tuple[list[Posting], dict]:
    """Run one JSearch query. Returns (postings, meta).

    meta = {"cached": bool, "credits": int, "raw_count": int}. A cached replay costs
    no API credits; a live call costs one credit per page.
    """
    num_pages = max(1, min(int(num_pages), config.MAX_PAGES_PER_CALL))
    params = {
        "query": query,
        "country": country.lower(),
        "date_posted": date_posted,
        "num_pages": num_pages,
    }
    if remote_only:
        params["work_from_home"] = "true"

    path = _cache_path(params)
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < config.JOBS_CACHE_HOURS * 3600
    if config.JOBS_USE_CACHE and fresh:
        payload, cached = json.loads(path.read_text(encoding="utf-8")), True
    else:
        payload, cached = _request(params), False
        try:  # the cache only saves credits: a failed write must never fail the search
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass

    data = payload.get("data") or {}
    raw_jobs = data.get("jobs", []) if isinstance(data, dict) else data  # v5 vs older shape
    postings = [p for r in raw_jobs if (p := from_jsearch(r, source_query=query))]
    return postings, {"cached": cached, "credits": 0 if cached else num_pages, "raw_count": len(raw_jobs)}
