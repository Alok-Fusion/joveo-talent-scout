"""Pydantic schemas the LLM fills through structured output (never parsed from free text)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """The hiring request, normalised. Filled at intake and refined by clarifying answers."""

    role: str = Field(description="Specific job title, e.g. 'Data Analyst', 'Civil Engineer'.")
    location: str = Field(description="Search location in plain words, e.g. 'Bangalore', 'Austin, Texas', 'Texas'.")
    country_code: str = Field(description="ISO 3166-1 alpha-2 code of the location, lowercase, e.g. 'in', 'us'.")
    location_scope: Literal["city", "region", "country", "remote"] = Field(
        description="How wide the location is: one city, a state/region, a whole country, or remote."
    )
    seniority: Literal["any", "entry", "mid", "senior", "lead"] = "any"
    work_mode: Literal["any", "onsite", "remote", "hybrid"] = "any"
    currency: str = Field(description="ISO currency for pay figures, e.g. 'INR', 'USD'. Default: the location's currency.")
    salary_period: Literal["year", "month", "hour"] = Field(
        default="year", description="Period to report pay in. Default 'year'."
    )
    other_details: str = Field(default="", description="Any other detail from the user, verbatim, else ''.")


class IntakeAssessment(BaseModel):
    """Intake decision: is the request specific enough to search for?"""

    request: HiringRequest
    is_clear: bool = Field(
        description="True only if the role names one job family AND the location resolves to one clear search area."
    )
    ambiguities: list[str] = Field(
        default_factory=list, description="What is unclear, one short item each. Empty if is_clear."
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 targeted questions that resolve the ambiguities; each offers concrete options. Empty if is_clear.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Defaults you filled in that the user did not state (e.g. currency, seniority=any).",
    )


class SearchPlan(BaseModel):
    """What to search for. The user may approve or edit this before fetching."""

    title_variants: list[str] = Field(
        min_length=1, max_length=5,
        description="1-5 job titles employers actually use for this role, main title first.",
    )
    location: str = Field(description="Location to put in the search query, e.g. 'Bangalore'.")
    country_code: str = Field(description="ISO alpha-2, lowercase.")
    date_posted: Literal["week", "month", "all"] = Field(
        default="month", description="Recency window. 'month' unless broadening."
    )
    remote_only: bool = False
    target_postings: int = Field(default=50, ge=10, le=300, description="How many unique postings to aim for.")
    rationale: str = Field(description="One sentence on why these titles and this scope.")
