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
    currency: str = Field(
        description="ISO currency for pay figures, e.g. 'INR', 'USD'. Default: the location's currency."
    )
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
    stated_currency: str | None = Field(
        default=None,
        description="ISO currency ONLY if the user explicitly asked for one in the request or answers; else null.",
    )


class SearchPlan(BaseModel):
    """What to search for. The user may approve or edit this before fetching."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=5,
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


# ------------------------------------------------------------------ analysis (per batch)
class SalaryMention(BaseModel):
    """Pay stated in the posting text, as full numbers (6 LPA -> 600000, $45/hr -> 45)."""

    min: float | None = None
    max: float | None = None
    currency: str = Field(description="ISO code, e.g. INR, USD.")
    period: Literal["year", "month", "week", "day", "hour"]


class PostingFacts(BaseModel):
    posting_id: str
    relevant: bool = Field(description="True if this job is the requested role (same job family and level band).")
    skills: list[str] = Field(
        default_factory=list,
        max_length=15,
        description="Skills/tools the posting asks for, canonical names (PostgreSQL, Power BI, Python, Excel).",
    )
    salary: SalaryMention | None = Field(default=None, description="Only if pay is stated in the text; else null.")
    seniority: Literal["entry", "mid", "senior", "lead", "unknown"] = "unknown"


class BatchAnalysis(BaseModel):
    postings: list[PostingFacts]


# ------------------------------------------------------------------ the brief
class Insight(BaseModel):
    category: Literal["demand", "compensation", "skills", "competition"]
    finding: str = Field(description="One specific sentence that quotes the numbers from the cited fact.")
    evidence_key: str = Field(description="The key of the fact this insight is based on, copied exactly from FACTS.")
    # Set by code from the fact table, never by the model:
    evidence_postings: int = 0
    confidence: Literal["High", "Medium", "Low"] = "Low"


class Recommendations(BaseModel):
    job_title: str = Field(description="The title to advertise under, based on the most common relevant titles.")
    salary_band_low: float | None = Field(description="From the salary stats (e.g. P25); null if no pay data.")
    salary_band_high: float | None = Field(description="From the salary stats (e.g. P75); null if no pay data.")
    currency: str
    period: Literal["year", "month", "hour"]
    top_skills: list[str] = Field(
        min_length=1, max_length=6, description="Skills to lead the JD with, most requested first."
    )
    rationale: str = Field(description="One or two sentences on why.")


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One line, citing the signals used.")


class MarketBriefDraft(BaseModel):
    """What the LLM writes. Run notes and evidence counts are added by code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[Insight] = Field(min_length=1, max_length=8)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA]
    assumptions: list[str]
    searches: list[dict]
    postings_fetched: int
    postings_analysed: int
    postings_relevant: int
    broaden_retries: list[str]
    api_credits_used: int
    llm_calls: dict = Field(default_factory=dict, description="Successful calls per model in this run.")
    errors: list[str]
    data_caveats: list[str]


class MarketBrief(MarketBriefDraft):
    """The final brief: the LLM draft plus run notes and the numbers behind it."""

    role: str
    location: str
    generated_at: str
    run_notes: RunNotes
    stats: dict
