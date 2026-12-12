"""The Posting model, plus cleaning and de-duplication of raw jobs-API records.

Everything downstream (analysis, stats, the brief) works on `Posting`, never on
the raw API JSON, so a second jobs provider only needs its own `from_*` mapper.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from pydantic import BaseModel

from app.config import DESCRIPTION_CHARS

# JSearch gives no salary currency, so it is inferred from the posting's country.
COUNTRY_CURRENCY = {
    "IN": "INR",
    "US": "USD",
    "GB": "GBP",
    "CA": "CAD",
    "AU": "AUD",
    "SG": "SGD",
    "AE": "AED",
    "DE": "EUR",
    "FR": "EUR",
    "NL": "EUR",
    "IE": "EUR",
    "ES": "EUR",
    "IT": "EUR",
}

PERIODS = {"YEAR": "year", "MONTH": "month", "WEEK": "week", "DAY": "day", "HOUR": "hour"}


class Posting(BaseModel):
    id: str
    title: str
    employer: str
    city: str | None = None
    state: str | None = None
    country: str | None = None
    is_remote: bool = False
    posted_at: datetime | None = None
    publisher: str | None = None
    employment_type: str | None = None
    apply_link: str | None = None
    description: str = ""
    # Salary exactly as the API gave it (not yet normalised to one period/currency).
    salary_min: float | None = None
    salary_max: float | None = None
    salary_period: str | None = None  # year / month / week / day / hour
    salary_currency: str | None = None
    source_query: str = ""

    @property
    def location(self) -> str:
        parts = [p for p in (self.city, self.state, self.country) if p]
        return ", ".join(parts) + (" (remote)" if self.is_remote else "")

    @property
    def dedupe_key(self) -> str:
        """Same job re-posted on several boards: same title + employer + city."""
        return "|".join(_norm(x) for x in (self.title, self.employer, self.city or ""))


def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text)  # "(M/F)", "[Remote]"
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _parse_dt(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _num(value) -> float | None:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def from_jsearch(raw: dict, source_query: str = "") -> Posting | None:
    """Map one JSearch record to a Posting. Returns None for unusable records."""
    title = (raw.get("job_title") or "").strip()
    job_id = raw.get("job_id")
    if not title or not job_id:
        return None
    country = (raw.get("job_country") or "").upper() or None
    period = PERIODS.get(str(raw.get("job_salary_period") or "").upper())
    smin, smax = _num(raw.get("job_min_salary")), _num(raw.get("job_max_salary"))
    if smin and smax and smin > smax:
        smin, smax = smax, smin
    has_salary = bool(smin or smax)
    return Posting(
        id=str(job_id),
        title=title,
        employer=(raw.get("employer_name") or "Unknown employer").strip(),
        city=raw.get("job_city"),
        state=raw.get("job_state"),
        country=country,
        is_remote=bool(raw.get("job_is_remote")),
        posted_at=_parse_dt(raw.get("job_posted_at_datetime_utc")),
        publisher=raw.get("job_publisher"),
        employment_type=raw.get("job_employment_type"),
        apply_link=raw.get("job_apply_link"),
        description=(raw.get("job_description") or "")[:DESCRIPTION_CHARS],
        salary_min=smin,
        salary_max=smax,
        salary_period=period if has_salary else None,
        salary_currency=COUNTRY_CURRENCY.get(country or "") if has_salary else None,
        source_query=source_query,
    )


def dedupe(existing: list[Posting], new: list[Posting]) -> tuple[list[Posting], int]:
    """Append `new` to `existing`, skipping repeats by API id and by title+employer+city.

    Returns (merged list, number of duplicates dropped).
    """
    seen_ids = {p.id for p in existing}
    seen_keys = {p.dedupe_key for p in existing}
    merged, dropped = list(existing), 0
    for p in new:
        if p.id in seen_ids or p.dedupe_key in seen_keys:
            dropped += 1
            continue
        seen_ids.add(p.id)
        seen_keys.add(p.dedupe_key)
        merged.append(p)
    return merged, dropped


_REQ_HEADINGS = re.compile(
    r"(requirements?|qualifications?|skills|must[- ]haves?|what you('ll)? (need|bring)|"
    r"who you are|you have|experience required|key competenc|technical expertise|eligibility)",
    re.IGNORECASE,
)


def requirements_excerpt(description: str, limit: int) -> str:
    """The part of a description most likely to list skills.

    Job ads usually open with company boilerplate and list requirements later, so
    start at the first requirements-style heading when there is one.
    """
    text = " ".join(description.split())
    if len(text) <= limit:
        return text
    m = _REQ_HEADINGS.search(text, 200)  # skip a heading-like word in the first line
    start = max(0, m.start() - 100) if m else 0
    excerpt = text[start : start + limit]
    if len(excerpt) < limit and start:  # requirements near the end: pad with the opening
        excerpt = text[: limit - len(excerpt)] + " ... " + excerpt
    return excerpt


_FILLER = {
    "senior",
    "sr",
    "junior",
    "jr",
    "lead",
    "principal",
    "staff",
    "associate",
    "assistant",
    "i",
    "ii",
    "iii",
    "iv",
    "intern",
    "trainee",
    "head",
    "of",
    "and",
    "the",
    "a",
    "in",
    "for",
}


def _core_words(title: str) -> set[str]:
    return {w.rstrip("s") for w in _norm(title).split() if w not in _FILLER}


def is_relevant(title: str, variants: list[str]) -> bool:
    """A posting counts as relevant if its title contains every core word of at least
    one planned title variant ("Senior Lead Data Analyst" matches "Data Analyst")."""
    words = _core_words(title)
    return any((core := _core_words(v)) and core <= words for v in variants)


def days_old(p: Posting, now: datetime | None = None) -> int | None:
    if not p.posted_at:
        return None
    now = now or datetime.now(UTC)
    posted = p.posted_at if p.posted_at.tzinfo else p.posted_at.replace(tzinfo=UTC)
    return max(0, (now - posted).days)
