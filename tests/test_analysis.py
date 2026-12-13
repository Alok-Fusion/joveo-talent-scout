"""Phase 4 tests: pay normalisation, skill merging, confidence rules, brief guards, memory."""

import pytest

from app import analysis, graph
from app.postings import from_jsearch
from app.schemas import HiringOutlook, Insight, MarketBriefDraft, PostingFacts, Recommendations, SalaryMention
from app.stats import canonical_skill, compute_stats, confidence_for, posting_pay
from tests.helpers import resume, run


def job(i, **kw):
    return from_jsearch(
        {
            "job_id": f"j{i}",
            "job_title": "Data Analyst",
            "employer_name": f"E{i}",
            "job_city": "Bengaluru",
            "job_country": "IN",
            **kw,
        }
    )


def test_skill_variants_merge():
    assert canonical_skill("Postgres") == canonical_skill("postgreSQL ") == "PostgreSQL"
    assert canonical_skill("MS-Excel") == canonical_skill("Advanced Excel") == "Excel"


def test_hourly_text_pay_is_annualised_and_converted():
    p = job(1)
    f = PostingFacts(
        posting_id="j1", relevant=True, salary=SalaryMention(min=40, max=50, currency="USD", period="hour")
    )
    value, src = posting_pay(p, f, "USD")
    assert value == 45 * 2080 and src == "text"
    value_inr, src = posting_pay(p, f, "INR")
    assert src == "text_converted" and value_inr == pytest.approx(45 * 2080 * 85)


def test_implausible_pay_dropped():
    p = job(1, job_min_salary=6, job_max_salary=9, job_salary_period="YEAR")  # "6-9" meaning LPA
    assert posting_pay(p, None, "INR") == (None, "implausible")


def test_stats_skills_once_per_posting_and_percentiles():
    posts = [
        job(i, job_min_salary=s, job_max_salary=s, job_salary_period="YEAR")
        for i, s in enumerate([500000, 600000, 700000, 800000])
    ] + [job(9)]
    facts = {
        p.id: PostingFacts(posting_id=p.id, relevant=True, skills=["Postgres", "PostgreSQL", "SQL"]) for p in posts
    }
    facts["j9"] = PostingFacts(posting_id="j9", relevant=False)
    s = compute_stats(posts, facts, "INR", "year", set())
    assert s["postings_relevant"] == 4
    assert dict((k, c) for k, c, _ in s["skills"]) == {"PostgreSQL": 4, "SQL": 4}  # counted once per posting
    assert (s["salary"]["p25"], s["salary"]["median"], s["salary"]["p75"]) == (575000, 650000, 725000)
    assert s["salary"]["share_disclosing_pay_pct"] == 100.0


def test_confidence_thresholds():
    assert confidence_for(35, 100) == "High"
    assert confidence_for(35, 15) == "Medium"  # whole sample thin -> capped
    assert confidence_for(12, 100) == "Medium" and confidence_for(4, 100) == "Low"


def _draft(key="skills.SQL", band=(1, 2)):
    return MarketBriefDraft(
        summary="s",
        insights=[Insight(category="skills", finding="f", evidence_key=key, evidence_postings=999, confidence="High")],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band_low=band[0],
            salary_band_high=band[1],
            currency="INR",
            period="year",
            top_skills=["SQL"],
            rationale="r",
        ),
        hiring_outlook=HiringOutlook(rating="Competitive", reason="r"),
    )


@pytest.fixture
def brief_fakes(fakes, monkeypatch):
    """Extend the phase-3 fakes: batches return facts, the brief writer returns `draft`."""
    state = {"draft": _draft()}
    orig = graph.structured

    class F:
        def __init__(self, fn):
            self.fn = fn

        def invoke(self, prompt):
            return self.fn(prompt)

    def structured(schema):
        if schema.__name__ == "BatchAnalysis":

            def out(prompt):
                import re

                ids = re.findall(r"^\[(j\d+)\]", prompt, re.M)
                return schema(postings=[PostingFacts(posting_id=i, relevant=True, skills=["SQL"]) for i in ids])

            return F(out)
        if schema.__name__ == "MarketBriefDraft":
            return F(
                lambda p: (
                    state["draft"]
                    if not isinstance(state["draft"], Exception)
                    else (_ for _ in ()).throw(state["draft"])
                )
            )
        return orig(schema)

    monkeypatch.setattr(graph, "structured", structured)
    monkeypatch.setattr(analysis, "structured", structured)
    return state


def test_brief_evidence_comes_from_facts_not_model(brief_fakes):
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "b1")
    out = resume(app, "software", "b1")
    ins = out["brief"].insights[0]
    assert ins.evidence_postings == 15 and ins.confidence == "Medium"  # model said 999/High
    assert out["brief"].recommendations.salary_band_low is None  # no pay data -> no band
    assert "## Run notes" in out["brief_markdown"] and out["brief"].run_notes.questions_asked


def test_unknown_fact_key_dropped_and_llm_failure_falls_back(brief_fakes):
    brief_fakes["draft"] = _draft(key="skills.Cobol")
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "b2")
    out = resume(app, "software", "b2")
    notes = out["brief"].run_notes.errors
    assert any("Cobol" in e for e in notes)
    assert out["brief"].insights and all(i.evidence_key in out_keys(out) for i in out["brief"].insights)

    brief_fakes["draft"] = RuntimeError("both models down")
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "b3")
    out = resume(app, "software", "b3")
    assert out["brief"].insights and any("deterministic" in e for e in out["brief"].run_notes.errors)


def out_keys(out):
    from app.stats import fact_table

    return {f["key"] for f in fact_table(out["stats"])}


def test_stated_currency_is_remembered_across_runs(brief_fakes, monkeypatch):
    from langgraph.store.memory import InMemoryStore

    inner = graph.structured

    def structured(schema):
        r = inner(schema)
        if schema.__name__ != "IntakeAssessment":
            return r

        class W:
            def invoke(self, p):
                return r.invoke(p).model_copy(update={"stated_currency": "usd"})

        return W()

    monkeypatch.setattr(graph, "structured", structured)
    store = InMemoryStore()
    app = graph.build_graph(store=store)
    run(app, {"raw_request": "x", "user_id": "alok", "stated_currency": "usd"}, "m1")
    resume(app, "software", "m1")
    assert store.get(("preferences", "alok"), "defaults").value == {"currency": "USD"}
    assert graph._prefs(store, "alok") == {"currency": "USD"}  # what the next run's intake sees


# ------------------------------------------------------------------ edge cases (spec step 6)
def test_more_than_200_postings_are_batched_and_merged(brief_fakes, monkeypatch):
    """250 postings -> 17 parallel batches of <=15; every posting analysed exactly once."""
    import itertools

    from app import jobs_api

    ids = itertools.count()

    def big_search(query, country, date_posted="month", num_pages=1, remote_only=False):
        jobs = [
            from_jsearch(
                {
                    "job_id": f"j{(n := next(ids))}",
                    "job_title": "Software Engineer",
                    "employer_name": f"Co{n}",
                    "job_city": "Austin",
                }
            )
            for _ in range(250)
        ]
        return jobs, {"cached": False, "credits": 1, "raw_count": 250}

    monkeypatch.setattr(jobs_api, "search", big_search)
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "e1")
    out = resume(app, "software", "e1")
    assert len(out["postings"]) == 250
    assert len(out["batch_results"]) == 250 and len({f["posting_id"] for f in out["batch_results"]}) == 250
    assert out["stats"]["postings_relevant"] == 250 and out["brief"].insights[0].confidence == "High"


def test_jobs_api_down_still_returns_a_brief(brief_fakes, monkeypatch):
    """Every search fails (rate limit / timeout): no crash, retries used, errors reported."""
    from app import jobs_api

    def down(*a, **k):
        raise jobs_api.JobsAPIError("HTTP 429: rate limited, gave up after 3 attempts")

    monkeypatch.setattr(jobs_api, "search", down)
    app = graph.build_graph()
    run(app, {"raw_request": "x", "user_id": "u"}, "e2")
    out = resume(app, "software", "e2")
    b = out["brief"]
    assert out["fetch_rounds"] == 3 and b.run_notes.postings_relevant == 0
    assert b.hiring_outlook.rating == "Hard to fill" and b.recommendations.salary_band_low is None
    assert any("429" in e for e in b.run_notes.errors)
    assert any("Thin sample" in c for c in b.run_notes.data_caveats)


def test_mixed_hourly_annual_and_missing_pay():
    """Hourly + annual + no-pay postings land in one annual figure; missing pay is just not counted."""
    posts = [
        job(1, job_min_salary=50, job_max_salary=50, job_salary_period="HOUR", job_country="US"),
        job(2, job_min_salary=120000, job_max_salary=120000, job_salary_period="YEAR", job_country="US"),
        job(3, job_country="US"),
    ]
    facts = {p.id: PostingFacts(posting_id=p.id, relevant=True) for p in posts}
    sal = compute_stats(posts, facts, "USD", "year", set())["salary"]
    assert sal["postings_with_pay"] == 2 and sal["share_disclosing_pay_pct"] == 66.7
    assert sal["min"] == 104000 and sal["max"] == 120000  # 50/h x 2080


def _outlook_stats(n, fresh, employers, broadened=False, senior=0):
    return {
        "postings_relevant": n,
        "search_broadened": broadened,
        "recency": {"posted_last_7_days": fresh, "with_date": n},
        "employers": {"distinct": employers},
        "seniority": {"senior": senior, "mid": n - senior},
        "salary": {"share_disclosing_pay_pct": 0},
    }


def test_outlook_rules():
    """The rating is fixed by rules; a small unbroadened sample is not proof of a scarce market."""
    from app.stats import outlook_rating

    assert outlook_rating(_outlook_stats(5, 1, 4, broadened=True))[0] == "Hard to fill"
    assert outlook_rating(_outlook_stats(19, 12, 17))[0] == "Competitive"  # thin sample, busy market
    assert outlook_rating(_outlook_stats(40, 10, 30))[0] == "Favourable"  # 25% fresh
    assert outlook_rating(_outlook_stats(60, 30, 25))[0] == "Competitive"
    assert outlook_rating(_outlook_stats(80, 60, 45, senior=50))[0] == "Hard to fill"  # hot + senior


def test_employer_name_variants_merge():
    from app.stats import employer_key

    assert employer_key("ABB") == employer_key("Abb India Limited") == employer_key("ABB Ltd.") == "abb"
    assert employer_key("Charles Schwab") != employer_key("Charles River")  # real name words are kept
    posts = [job(1, employer_name="ABB"), job(2, employer_name="ABB"), job(3, employer_name="Abb India Limited")]
    facts = {p.id: PostingFacts(posting_id=p.id, relevant=True) for p in posts}
    s = compute_stats(posts, facts, "INR", "year", set())
    assert s["employers"]["distinct"] == 1 and s["employers"]["top"] == [("ABB", 3)]


def test_prose_numbers_are_checked_against_facts():
    facts = ["SQL is requested in 12 of 37 postings (32.4%).", "3 employers post 3 roles each."]
    assert analysis.unverified_numbers(["SQL appears in 32% of 37 postings, in 2026."], facts) == []
    assert analysis.unverified_numbers(["The top four firms each post 3 roles."], facts) == ["'four'"]
    assert analysis.unverified_numbers(["Median pay is 9,99,000."], facts) == ["999000"]


def test_singular_wording_for_one_posting():
    from app.stats import fact_table, outlook_rating

    s = compute_stats([job(1)], {"j1": PostingFacts(posting_id="j1", relevant=True)}, "INR", "year", set())
    s["search_broadened"] = True
    text = " ".join(f["fact"] for f in fact_table(s)) + " " + outlook_rating(s)[1]
    assert "1 relevant unique posting (" in text and "1 distinct employer;" in text
    assert "Only 1 relevant posting even" in text and "postings" not in text.split("(")[0]


def test_model_calls_are_counted_per_run():
    """Two runs on one server keep separate counts (keyed by the LangGraph thread_id)."""
    from typing import TypedDict

    from langchain_core.runnables import RunnableLambda
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    from app import llm

    class S(TypedDict):
        x: int

    model = llm._tracked("fake:model", RunnableLambda(lambda v: v))

    def node(_):
        model.invoke(1)  # no config passed: the thread id must still arrive
        return {"x": 1}

    g = StateGraph(S)
    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    app = g.compile(checkpointer=MemorySaver())
    app.invoke({"x": 0}, {"configurable": {"thread_id": "run-a"}})
    for _ in range(2):
        app.invoke({"x": 0}, {"configurable": {"thread_id": "run-b"}})
    assert llm.usage_for("run-a") == {"fake:model": 1}
    assert llm.usage_for("run-b") == {"fake:model": 2}
    assert llm.usage_for("run-a") == {}  # cleared after reading
