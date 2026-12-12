"""Deterministic market statistics. The LLM extracts facts per posting; Python counts.

Keeping arithmetic out of the LLM is what makes every number in the brief
traceable: each figure here is a count or percentile over real posting ids.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter

from app.postings import Posting, days_old
from app.schemas import PostingFacts

# ---------------------------------------------------------------- pay
TO_YEAR = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080}  # 40h x 52w

# Approximate fixed FX rates (units of currency per 1 USD). Only used when a posting's
# pay is in a different currency from the one requested; every conversion is
# reported in the brief's caveats. Edit here if precision matters.
USD_RATE = {"USD": 1.0, "INR": 85.0, "EUR": 0.92, "GBP": 0.79, "CAD": 1.37, "AUD": 1.52,
            "SGD": 1.34, "AED": 3.67}

# Plausible annual pay per currency; outside this a figure is almost surely a parsing
# slip (e.g. "6" meaning 6 LPA, or a monthly figure labelled yearly). Dropped and counted.
PLAUSIBLE_YEAR_USD = (3_000, 1_000_000)


def annualise(amount: float, period: str) -> float:
    return amount * TO_YEAR.get(period, 1)


def convert(amount: float, src: str, dst: str) -> float | None:
    if src == dst:
        return amount
    if src not in USD_RATE or dst not in USD_RATE:
        return None
    return amount / USD_RATE[src] * USD_RATE[dst]


def posting_pay(p: Posting, facts: PostingFacts | None, currency: str) -> tuple[float | None, str]:
    """Midpoint annual pay for one posting in `currency`, and where it came from.

    Source priority: the API's structured salary fields, then pay the LLM found in the
    description. Returns (None, reason) when there is no usable figure.
    """
    if p.salary_min or p.salary_max:
        lo, hi, cur, per, src = p.salary_min, p.salary_max, p.salary_currency, p.salary_period, "api"
    elif facts and facts.salary and (facts.salary.min or facts.salary.max):
        s = facts.salary
        lo, hi, cur, per, src = s.min, s.max, s.currency.upper(), s.period, "text"
    else:
        return None, "none"
    mid = ((lo or hi) + (hi or lo)) / 2
    yearly = annualise(mid, per or "year")
    value = convert(yearly, cur or currency, currency)
    if value is None:
        return None, "unknown_currency"
    in_usd = convert(value, currency, "USD") or value
    if not PLAUSIBLE_YEAR_USD[0] <= in_usd <= PLAUSIBLE_YEAR_USD[1]:
        return None, "implausible"
    return value, src + ("_converted" if (cur or currency) != currency else "")


# ---------------------------------------------------------------- skills
# Spelling variants -> one canonical name (keys lowercase, punctuation stripped).
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel", "excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js", "react js": "React", "reactjs": "React",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP", "azure": "Azure",
    "microsoft azure": "Azure", "sql": "SQL", "mysql": "MySQL", "ms sql": "SQL Server",
    "mssql": "SQL Server", "sql server": "SQL Server", "tableau": "Tableau", "python": "Python",
    "py": "Python", "golang": "Go", "go": "Go", "c sharp": "C#", "csharp": "C#", "c#": "C#",
    "ml": "Machine Learning", "machine learning": "Machine Learning", "ci cd": "CI/CD",
    "cicd": "CI/CD", "ci/cd": "CI/CD", "autocad": "AutoCAD", "auto cad": "AutoCAD",
    "communication skills": "Communication", "communication": "Communication",
    "stakeholder management": "Stakeholder Management", "gen ai": "Generative AI",
    "genai": "Generative AI", "generative ai": "Generative AI", "llm": "LLMs", "llms": "LLMs",
}


def canonical_skill(name: str) -> str:
    key = re.sub(r"[^a-z0-9#+/ ]+", " ", name.lower()).strip()
    key = " ".join(key.split())
    return ALIASES.get(key, name.strip())


# ---------------------------------------------------------------- recompute everything
def _pct(n: int, d: int) -> float:
    return round(100 * n / d, 1) if d else 0.0


def compute_stats(
    postings: list[Posting], facts: dict[str, PostingFacts], currency: str, period: str,
    fallback_relevant: set[str],
) -> dict:
    # Relevance: the LLM's per-posting judgement; title match if the LLM skipped one.
    relevant = [p for p in postings
                if (facts[p.id].relevant if p.id in facts else p.id in fallback_relevant)]
    n = len(relevant)

    # Demand & volume
    ages = [d for p in relevant if (d := days_old(p)) is not None]
    employers = Counter(p.employer for p in relevant)
    titles = Counter(p.title for p in relevant)

    # Skills: counted once per posting (set), variants merged
    skill_counts: Counter = Counter()
    for p in relevant:
        f = facts.get(p.id)
        if f:
            skill_counts.update({canonical_skill(s) for s in f.skills if s.strip()})

    # Pay
    pays, sources = [], Counter()
    for p in relevant:
        value, src = posting_pay(p, facts.get(p.id), currency)
        sources[src] += 1
        if value is not None:
            pays.append(value / TO_YEAR[period])
    salary: dict = {"currency": currency, "period": period, "postings_with_pay": len(pays),
                    "share_disclosing_pay_pct": _pct(len(pays), n),
                    "sources": dict(sources)}
    if pays:
        pays.sort()
        q = statistics.quantiles(pays, n=4, method="inclusive") if len(pays) >= 2 else [pays[0]] * 3
        salary.update(p25=round(q[0]), median=round(q[1]), p75=round(q[2]),
                      min=round(pays[0]), max=round(pays[-1]))

    seniority = Counter((facts[p.id].seniority if p.id in facts else "unknown") for p in relevant)
    return {
        "postings_fetched": len(postings),
        "postings_relevant": n,
        "postings_excluded_as_irrelevant": len(postings) - n,
        "recency": {
            "with_date": len(ages),
            "median_days_old": statistics.median(ages) if ages else None,
            "posted_last_7_days": sum(a <= 7 for a in ages),
            "posted_last_30_days": sum(a <= 30 for a in ages),
        },
        "employers": {"distinct": len(employers), "top": employers.most_common(10)},
        "top_titles": titles.most_common(5),
        "remote_share_pct": _pct(sum(p.is_remote for p in relevant), n),
        "skills": [(s, c, _pct(c, n)) for s, c in skill_counts.most_common(15)],
        "salary": salary,
        "seniority": dict(seniority),
        "relevant_ids": [p.id for p in relevant],
    }


def fact_table(stats: dict) -> list[dict]:
    """Numbered facts the brief writer must cite. n = postings behind the fact."""
    n = stats["postings_relevant"]
    rec, sal, emp = stats["recency"], stats["salary"], stats["employers"]
    facts = [
        {"key": "demand.volume", "n": n,
         "fact": f"{n} relevant unique postings ({stats['postings_fetched']} fetched, "
                 f"{stats['postings_excluded_as_irrelevant']} excluded as other roles)."},
        {"key": "demand.recency", "n": rec["with_date"],
         "fact": f"{rec['posted_last_7_days']} of {rec['with_date']} dated postings were posted in the last 7 days; "
                 f"median age {rec['median_days_old']} days."},
        {"key": "competition.employers", "n": n,
         "fact": f"{emp['distinct']} distinct employers; top: "
                 + ", ".join(f"{e} ({c})" for e, c in emp["top"][:5]) + "."},
        {"key": "demand.remote", "n": n, "fact": f"{stats['remote_share_pct']}% of postings are remote."},
        {"key": "compensation.disclosure", "n": n,
         "fact": f"{sal['postings_with_pay']} of {n} postings ({sal['share_disclosing_pay_pct']}%) state pay."},
    ]
    if sal.get("median") is not None:
        facts.append({"key": "compensation.range", "n": sal["postings_with_pay"],
                      "fact": f"Pay ({sal['currency']} per {sal['period']}, {sal['postings_with_pay']} posting(s)): "
                              f"median {sal['median']:,}, middle 50% {sal['p25']:,}-{sal['p75']:,}, "
                              f"range {sal['min']:,}-{sal['max']:,}."})
    for skill, c, pct in stats["skills"][:10]:
        facts.append({"key": f"skills.{skill}", "n": c, "fact": f"{skill} is requested in {c} of {n} postings ({pct}%)."})
    if stats["seniority"]:
        facts.append({"key": "demand.seniority", "n": n, "fact": f"Seniority mix: {stats['seniority']}."})
    return facts


# Confidence thresholds (see README): based on how many postings back the finding.
# n>=30 gives roughly +/-18 points of error on a share at 95% confidence; n<10, +/-30 or worse.
HIGH_MIN, MEDIUM_MIN = 30, 10


def confidence_for(n_evidence: int, n_relevant: int) -> str:
    level = "High" if n_evidence >= HIGH_MIN else "Medium" if n_evidence >= MEDIUM_MIN else "Low"
    if n_relevant < 20 and level == "High":  # whole sample is thin: cap at Medium
        level = "Medium"
    return level
