"""Offline fakes for the LLM and the jobs API, shared by every test module."""

import itertools

import pytest
from langchain_core.messages import AIMessage

from app import analysis, graph, jobs_api
from app.postings import from_jsearch
from app.schemas import IntakeAssessment, SearchPlan
from tests.helpers import PLAN, REQ, FakeStructured


@pytest.fixture
def fakes(monkeypatch):
    calls = {"intake": 0, "plan": 0, "search": 0}

    def outputs_for(schema):
        def out(prompt):
            if schema is IntakeAssessment:
                calls["intake"] += 1
                clear = "software" in prompt.lower().split("clarifying q&a so far:")[1].split("\n")[0]
                return IntakeAssessment(
                    request=REQ,
                    is_clear=clear,
                    questions=[] if clear else ["Which kind of engineer?"],
                    assumptions=["currency USD"],
                )
            if schema is SearchPlan:
                calls["plan"] += 1
                return PLAN
            raise RuntimeError(f"no fake for {schema.__name__}")  # analysis -> handled fallbacks

        return FakeStructured(out)

    monkeypatch.setattr(graph, "structured", outputs_for)
    monkeypatch.setattr(analysis, "structured", outputs_for)
    rounds = itertools.count(1)
    # Fake tool-calling model: one search on its first turn of each round, then it stops.
    monkeypatch.setattr(
        graph,
        "with_tools",
        lambda tools: FakeStructured(
            lambda msgs: (
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "id": "c1",
                            "args": {"query": f"Software Engineer in Austin round {next(rounds)}", "num_pages": 2},
                        }
                    ],
                )
                if len(msgs) == 1
                else AIMessage(content="done")
            )
        ),
    )

    ids = itertools.count()

    def fake_search(query, country, date_posted="month", num_pages=1, remote_only=False):
        calls["search"] += 1
        jobs = [
            from_jsearch(
                {
                    "job_id": f"j{next(ids)}",
                    "job_title": "Software Engineer",
                    "employer_name": f"Co{next(ids)}",
                    "job_city": "Austin",
                }
            )
            for n in range(5)
        ]
        return jobs, {"cached": False, "credits": num_pages, "raw_count": 5}

    monkeypatch.setattr(jobs_api, "search", fake_search)
    return calls
