"""Shared test helpers (plain functions and data; fixtures live in conftest.py)."""

from langgraph.types import Command

from app.schemas import HiringRequest, SearchPlan

REQ = HiringRequest(
    role="Software Engineer", location="Austin, Texas", country_code="us", location_scope="city", currency="USD"
)
PLAN = SearchPlan(
    title_variants=["Software Engineer", "Software Developer"],
    location="Austin, Texas",
    country_code="us",
    target_postings=40,
    rationale="test",
)


class FakeStructured:
    """Stands in for a LangChain runnable: .invoke(x) -> fn(x)."""

    def __init__(self, outputs):
        self.outputs = outputs

    def invoke(self, prompt, *args, **kwargs):
        return self.outputs(prompt)


def run(app, payload, tid):
    return app.invoke(payload, {"configurable": {"thread_id": tid}})


def resume(app, value, tid):
    return run(app, Command(resume=value), tid)
