"""Phase 3 tests: graph routing, both pauses and the broaden loop, fully offline.
The LLM and the jobs API are replaced by fakes, so these test OUR graph logic."""

from langchain_core.messages import AIMessage
from langgraph.types import Command

from app import config, graph
from tests.helpers import PLAN, FakeStructured, run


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
    monkeypatch.setattr(
        graph,
        "with_tools",
        lambda tools: FakeStructured(
            lambda msgs: AIMessage(
                content="",
                tool_calls=[{"name": "search_jobs", "id": "c", "args": {"query": "same query", "num_pages": 1}}],
            )
        ),
    )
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
