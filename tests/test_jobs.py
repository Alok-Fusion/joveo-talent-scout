"""Phase 2 tests: mapping, de-duplication, cache replay and API-failure handling.
No network: the jobs API is monkeypatched or replayed from fixtures."""

import json

import pytest

from app import config, jobs_api
from app.postings import dedupe, from_jsearch
from app.tools import search_jobs

RAW = {
    "job_id": "a1",
    "job_title": "Data Analyst (M/F)",
    "employer_name": "Acme",
    "job_city": "Bengaluru",
    "job_country": "IN",
    "job_posted_at_datetime_utc": "2026-12-07T00:00:00.000Z",
    "job_min_salary": 900000,
    "job_max_salary": 600000,
    "job_salary_period": "YEAR",
    "job_description": "SQL, Power BI " * 500,
}


def test_mapping_cleans_record():
    p = from_jsearch(RAW, "data analyst in Bangalore")
    assert (p.salary_min, p.salary_max) == (600000, 900000)  # swapped min/max fixed
    assert p.salary_currency == "INR" and p.salary_period == "year"
    assert len(p.description) <= config.DESCRIPTION_CHARS
    assert from_jsearch({"job_id": "x"}) is None  # no title -> unusable


def test_no_salary_means_no_currency():
    p = from_jsearch({**RAW, "job_min_salary": None, "job_max_salary": 0})
    assert p.salary_min is None and p.salary_currency is None


def test_dedupe_by_id_and_by_title_employer_city():
    a = from_jsearch(RAW)
    same_id = from_jsearch({**RAW, "job_title": "Other"})
    repost = from_jsearch({**RAW, "job_id": "b2", "job_title": "Data Analyst"})  # other board
    other = from_jsearch({**RAW, "job_id": "c3", "employer_name": "Globex"})
    merged, dropped = dedupe([a], [same_id, repost, other])
    assert [p.id for p in merged] == ["a1", "c3"] and dropped == 2


def test_tool_turns_api_error_into_message(monkeypatch):
    def boom(*a, **k):
        raise jobs_api.JobsAPIError("HTTP 429: rate limited")

    monkeypatch.setattr(jobs_api, "search", boom)
    msg = search_jobs.invoke(
        {"type": "tool_call", "id": "1", "name": "search_jobs", "args": {"query": "x in y", "country": "in"}}
    )
    assert "ERROR" in msg.content and msg.artifact["postings"] == [] and msg.artifact["error"]


def test_retries_then_gives_up(monkeypatch):
    calls = []

    class Resp:
        status_code, text, headers = 503, "down", {}

    monkeypatch.setattr(jobs_api.httpx, "get", lambda *a, **k: calls.append(1) or Resp())
    monkeypatch.setattr(jobs_api.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "RAPIDAPI_KEY", "test")
    with pytest.raises(jobs_api.JobsAPIError, match="gave up"):
        jobs_api._request({"query": "x"})
    assert len(calls) == jobs_api.MAX_ATTEMPTS


def test_cache_replay_costs_no_credits(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "JOBS_USE_CACHE", True)
    params = {"query": "q", "country": "in", "date_posted": "month", "num_pages": 1}
    jobs_api._cache_path(params).write_text(json.dumps({"data": {"jobs": [RAW]}}))
    monkeypatch.setattr(jobs_api, "_request", lambda p: pytest.fail("should not call API"))
    postings, meta = jobs_api.search("q", "IN")
    assert len(postings) == 1 and meta == {"cached": True, "credits": 0, "raw_count": 1}


def test_stale_cache_is_refetched(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    params = {"query": "q", "country": "in", "date_posted": "month", "num_pages": 1}
    path = jobs_api._cache_path(params)
    path.write_text(json.dumps({"data": {"jobs": []}}))
    os.utime(path, (0, 0))  # pretend it was written in 1970
    monkeypatch.setattr(jobs_api, "_request", lambda p: {"data": {"jobs": [RAW]}})
    postings, meta = jobs_api.search("q", "in")
    assert meta["cached"] is False and len(postings) == 1
