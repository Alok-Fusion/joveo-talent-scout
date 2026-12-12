"""Phase 3 tests: graph routing, both pauses and the broaden loop, fully offline.
The LLM and the jobs API are replaced by fakes, so these test OUR graph logic."""

import itertools

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from app import analysis, config, graph, jobs_api
from app.postings import from_jsearch
from app.schemas import HiringRequest, IntakeAssessment, SearchPlan

REQ = HiringRequest(role="Software Engineer", location="Austin, Texas", country_code="us",
                    location_scope="city", currency="USD")
PLAN = SearchPlan(title_variants=["Software Engineer", "Software Developer"], location="Austin, Texas",
                  country_code="us", target_postings=40, rationale="test")


class FakeStructured:
    def __init__(self, outputs):
        self.outputs = outputs

    def invoke(self, prompt):
        return self.outputs(prompt)


@pytest.fixture
def fakes(monkeypatch):
    calls = {"intake": 0, "plan": 0, "search": 0}

    def outputs_for(schema):
        def out(prompt):
            if schema is IntakeAssessment:
                calls["intake"] += 1
                clear = "software" in prompt.lower().split("clarifying q&a so far:")[1].split("\n")[0]
                return IntakeAssessment(request=REQ, is_clear=clear,
                                        questions=[] if clear else ["Which kind of engineer?"],
                                        assumptions=["currency USD"])
            if schema is SearchPlan:
                calls["plan"] += 1
                return PLAN
            raise RuntimeError(f"no fake for {schema.__name__}")  # analysis -> handled fallbacks
        return FakeStructured(out)

    monkeypatch.setattr(graph, "structured", outputs_for)
    monkeypatch.setattr(analysis, "structured", outputs_for)
    rounds = itertools.count(1)
    # Fake tool-calling model: one search on its first turn of each round, then it stops.
    monkeypatch.setattr(graph, "with_tools", lambda tools: FakeStructured(
        lambda msgs: AIMessage(content="", tool_calls=[
            {"name": "search_jobs", "id": "c1",
             "args": {"query": f"Software Engineer in Austin round {next(rounds)}", "num_pages": 2}}])
        if len(msgs) == 1 else AIMessage(content="done")))

    ids = itertools.count()

    def fake_search(query, country, date_posted="month", num_pages=1, remote_only=False):
        calls["search"] += 1
        jobs = [from_jsearch({"job_id": f"j{next(ids)}", "job_title": "Software Engineer",
                              "employer_name": f"Co{next(ids)}", "job_city": "Austin"}) for n in range(5)]
        return jobs, {"cached": False, "credits": num_pages, "raw_count": 5}

    monkeypatch.setattr(jobs_api, "search", fake_search)
    return calls


def run(app, payload, tid):
    return app.invoke(payload, {"configurable": {"thread_id": tid}})


def test_ambiguous_request_pauses_then_resumes(fakes):
    app = graph.build_graph()
    out = run(app, {"raw_request": "Engineer, Texas", "user_id": "u"}, "t1")
    assert out["__interrupt__"][0].value["questions"] == ["Which kind of engineer?"]
    assert fakes["search"] == 0  # nothing fetched before the user answers

    out = run(app, Command(resume=["Software, in Austin"]), "t1")
    assert out["qa"] == [{"question": "Which kind of engineer?", "answer": "Software, in Austin"}]
    assert out["clarify_rounds"] == 1 and out["is_clear"]


def test_too_few_postings_broadens_at_most_twice(fakes):
    app = graph.build_graph()
    out = run(app, {"raw_request": "x", "user_id": "u"}, "t2")
    out = run(app, Command(resume="software"), "t2")
    # each fetch round finds 5 relevant postings (< MIN_POSTINGS=20): 1 fetch + 2 broadens
    assert out["fetch_rounds"] == 3 and len(out["broaden_notes"]) == 2
    assert out["relevant_count"] == 15


def test_vague_answers_stop_after_two_rounds(fakes, monkeypatch):
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "t3")
    run(app, Command(resume="not sure"), "t3")
    out = run(app, Command(resume="whatever"), "t3")
    assert "__interrupt__" not in out and out["clarify_rounds"] == 2


def test_plan_review_pause_accepts_feedback_then_approval(fakes):
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u", "review_plan": True}, "t4")
    out = run(app, Command(resume="software"), "t4")
    assert out["__interrupt__"][0].value["kind"] == "review_plan"
    out = run(app, Command(resume="add Backend Engineer"), "t4")  # feedback -> re-plan -> pause again
    assert out["__interrupt__"][0].value["kind"] == "review_plan" and fakes["plan"] == 2
    out = run(app, Command(resume={"action": "edit", "plan": {"date_posted": "week"}}), "t4")
    assert out["search_log"][0]["date_posted"] == "week"  # the edit was used for the first fetch


def test_budget_guard(fakes, monkeypatch):
    monkeypatch.setattr(config, "MAX_API_CALLS_PER_RUN", 2)
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "t5")
    out = run(app, Command(resume="software"), "t5")
    assert out["credits_used"] <= 2


def test_repeated_query_is_not_refetched(fakes, monkeypatch):
    monkeypatch.setattr(graph, "with_tools", lambda tools: FakeStructured(
        lambda msgs: AIMessage(content="", tool_calls=[
            {"name": "search_jobs", "id": "c", "args": {"query": "same query", "num_pages": 1}}])))
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "t6")
    out = run(app, Command(resume="software"), "t6")
    assert fakes["search"] == 1 and out["fetch_rounds"] == 3


def test_single_call_model_loops_through_titles(fakes, monkeypatch):
    """A model that makes one call per turn still searches every title (gpt-oss on Groq)."""
    seen = []

    def one_call_per_turn(msgs):
        done = {m.content.split("'")[1] for m in msgs[1:] if hasattr(m, "tool_call_id")}
        todo = [t for t in PLAN.title_variants if f"{t} in Austin, Texas" not in done]
        if not todo:
            return AIMessage(content="done")
        q = f"{todo[0]} in Austin, Texas"
        seen.append(q)
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": q, "args": {"query": q}}])

    monkeypatch.setattr(graph, "with_tools", lambda tools: FakeStructured(one_call_per_turn))
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "t7")
    out = run(app, Command(resume="software"), "t7")
    first_round = [s["query"] for s in out["search_log"] if s["round"] == 1]
    assert first_round == ["Software Engineer in Austin, Texas", "Software Developer in Austin, Texas"]
