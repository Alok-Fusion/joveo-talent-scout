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
USD_RATE = {"USD": 1.0, "INR": 85.0, "EUR": 0.92, "GBP": 0.79, "CAD": 1.37, "AUD": 1.52, "SGD": 1.34, "AED": 3.67}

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
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "advanced excel": "Excel",
    "excel": "Excel",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "react js": "React",
    "reactjs": "React",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "sql": "SQL",
    "mysql": "MySQL",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "tableau": "Tableau",
    "python": "Python",
    "py": "Python",
    "golang": "Go",
    "go": "Go",
    "c sharp": "C#",
    "csharp": "C#",
    "c#": "C#",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ci cd": "CI/CD",
    "cicd": "CI/CD",
    "ci/cd": "CI/CD",
    "autocad": "AutoCAD",
    "auto cad": "AutoCAD",
    "communication skills": "Communication",
    "communication": "Communication",
    "stakeholder management": "Stakeholder Management",
    "gen ai": "Generative AI",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
}


def skill_key(name: str) -> str:
    """Normalised key used to merge variants: case, punctuation, -ise/-ize, a trailing
    'skills', then the alias table. "Data Visualisation" == "data visualization"."""
    key = re.sub(r"[^a-z0-9#+/ ]+", " ", name.lower())
    key = " ".join(key.split())
    key = re.sub(r"isation\b", "ization", re.sub(r"ise\b", "ize", key))
    key = re.sub(r" skills?$", "", key)
    alias = ALIASES.get(key)
    return alias.lower() if alias else key


def canonical_skill(name: str) -> str:
    """Display name: the alias if there is one, else the cleaned original spelling."""
    key = re.sub(r"[^a-z0-9#+/ ]+", " ", name.lower())
    key = re.sub(r" skills?$", "", " ".join(key.split()))
    return ALIASES.get(key, " ".join(name.split()))


# Legal-form and country words that make one company look like several.
_EMPLOYER_NOISE = {
    "private",
    "pvt",
    "ltd",
    "limited",
    "llc",
    "llp",
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "plc",
    "gmbh",
    "the",
    "india",
}


def plural(n: int, word: str) -> str:
    """'1 posting', '3 postings'."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def employer_key(name: str) -> str:
    """Merge key for employer names: "ABB", "Abb India Limited" and "ABB Ltd." -> "abb".
    Conservative: only legal-form/country words are dropped, never real name words."""
    words = re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split()
    core = [w for w in words if w not in _EMPLOYER_NOISE]
    return " ".join(core or words)


# ---------------------------------------------------------------- recompute everything
def _pct(n: int, d: int) -> float:
    return round(100 * n / d, 1) if d else 0.0


def compute_stats(
    postings: list[Posting],
    facts: dict[str, PostingFacts],
    currency: str,
    period: str,
    fallback_relevant: set[str],
) -> dict:
    # Relevance: the LLM's per-posting judgement; title match if the LLM skipped one.
    relevant = [p for p in postings if (facts[p.id].relevant if p.id in facts else p.id in fallback_relevant)]
    n = len(relevant)

    # Demand & volume
    ages = [d for p in relevant if (d := days_old(p)) is not None]
    # Employers: name variants merged, shown under the most common spelling.
    emp_spellings: dict[str, Counter] = {}
    for p in relevant:
        emp_spellings.setdefault(employer_key(p.employer), Counter())[p.employer] += 1
    employers = Counter({c.most_common(1)[0][0]: sum(c.values()) for c in emp_spellings.values()})
    titles = Counter(p.title for p in relevant)

    # Skills: counted once per posting (set of keys), variants merged by skill_key;
    # shown under the spelling most postings used (or the alias).
    key_counts: Counter = Counter()
    spellings: dict[str, Counter] = {}
    for p in relevant:
        f = facts.get(p.id)
        if not f:
            continue
        keys = {}
        for raw in f.skills:
            if raw.strip():
                keys.setdefault(skill_key(raw), canonical_skill(raw))
        key_counts.update(keys.keys())
        for k, shown in keys.items():
            spellings.setdefault(k, Counter())[shown] += 1
    skill_counts = Counter({spellings[k].most_common(1)[0][0]: c for k, c in key_counts.items()})

    # Pay
    pays, sources = [], Counter()
    for p in relevant:
        value, src = posting_pay(p, facts.get(p.id), currency)
        sources[src] += 1
        if value is not None:
            pays.append(value / TO_YEAR[period])
    salary: dict = {
        "currency": currency,
        "period": period,
        "postings_with_pay": len(pays),
        "share_disclosing_pay_pct": _pct(len(pays), n),
        "sources": dict(sources),
    }
    if pays:
        pays.sort()
        q = statistics.quantiles(pays, n=4, method="inclusive") if len(pays) >= 2 else [pays[0]] * 3
        salary.update(p25=round(q[0]), median=round(q[1]), p75=round(q[2]), min=round(pays[0]), max=round(pays[-1]))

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
    volume = {
        "key": "demand.volume",
        "n": n,
        "fact": f"{n} relevant unique {'posting' if n == 1 else 'postings'} ({stats['postings_fetched']} fetched, "
        f"{stats['postings_excluded_as_irrelevant']} excluded as other roles).",
    }
    if n == 0:  # nothing else can be said about an empty sample
        return [volume]
    facts = [
        volume,
        {
            "key": "demand.recency",
            "n": rec["with_date"],
            "fact": f"{rec['posted_last_7_days']} of {rec['with_date']} dated postings were posted in the last 7 days"
            + (f"; median age {rec['median_days_old']} days." if rec["median_days_old"] is not None else "."),
        },
        {
            "key": "competition.employers",
            "n": n,
            "fact": f"{emp['distinct']} distinct {'employer' if emp['distinct'] == 1 else 'employers'}; top: "
            + ", ".join(f"{e} ({c})" for e, c in emp["top"][:5])
            + ".",
        },
        {"key": "demand.remote", "n": n, "fact": f"{stats['remote_share_pct']}% of postings are remote."},
        {
            "key": "compensation.disclosure",
            "n": n,
            "fact": f"{sal['postings_with_pay']} of {n} postings ({sal['share_disclosing_pay_pct']}%) state pay.",
        },
    ]
    if sal.get("median") is not None:
        facts.append(
            {
                "key": "compensation.range",
                "n": sal["postings_with_pay"],
                "fact": f"Pay ({sal['currency']} per {sal['period']}, {sal['postings_with_pay']} posting(s)): "
                f"median {sal['median']:,}, middle 50% {sal['p25']:,}-{sal['p75']:,}, "
                f"range {sal['min']:,}-{sal['max']:,}.",
            }
        )
    for skill, c, pct in stats["skills"][:10]:
        facts.append(
            {"key": f"skills.{skill}", "n": c, "fact": f"{skill} is requested in {c} of {n} postings ({pct}%)."}
        )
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


# ---------------------------------------------------------------- hiring outlook (rule-based)
# Postings measure demand, not candidate supply, so the outlook reads demand pressure:
#   fresh_share     share of dated postings from the last 7 days  (how actively employers hire now)
#   employers       distinct employers                            (how many compete for the profile)
#   senior_share    share of postings at senior/lead level        (scarcer, slower-to-hire profiles)
# Thresholds are deliberately simple so they can be explained and tuned (README).
SCARCE_POSTINGS = 20  # below this even after broadening, the market is niche/small -> Hard to fill
COMPETITIVE_FRESH = 0.40  # 40%+ of postings are from the last week ...
COMPETITIVE_EMPLOYERS = 15  # ... and at least 15 employers are hiring
HOT_FRESH, HOT_EMPLOYERS, HOT_SENIOR = 0.60, 40, 0.50  # very hot market for a mostly senior profile


def outlook_signals(stats: dict) -> dict:
    rec, n = stats["recency"], stats["postings_relevant"]
    seniors = sum(v for k, v in stats["seniority"].items() if k in ("senior", "lead"))
    known = sum(v for k, v in stats["seniority"].items() if k != "unknown")
    return {
        "relevant_postings": n,
        "search_broadened": bool(stats.get("search_broadened", False)),
        "fresh_share": round(rec["posted_last_7_days"] / rec["with_date"], 2) if rec["with_date"] else 0.0,
        "employers": stats["employers"]["distinct"],
        "senior_share": round(seniors / known, 2) if known else 0.0,
        "pay_disclosure_pct": stats["salary"]["share_disclosing_pay_pct"],
    }


def outlook_rating(stats: dict) -> tuple[str, str]:
    """Return (rating, one-line reason) from the signals, by fixed rules."""
    s = outlook_signals(stats)
    fresh = f"{round(s['fresh_share'] * 100)}% posted in the last week"
    # Scarcity needs proof: the first search came back thin AND broadening didn't fix it.
    # A small sample from an unbroadened search only lowers confidence, not the rating.
    if s["relevant_postings"] < SCARCE_POSTINGS and s["search_broadened"]:
        return "Hard to fill", (
            f"{'No relevant postings' if s['relevant_postings'] == 0 else 'Only ' + plural(s['relevant_postings'], 'relevant posting')} "
            "even after broadening: a niche "
            "role or small market, so expect a thin candidate pool and a long search."
        )
    if s["fresh_share"] >= HOT_FRESH and s["employers"] >= HOT_EMPLOYERS and s["senior_share"] >= HOT_SENIOR:
        return "Hard to fill", (
            f"{s['employers']} employers, {fresh}, and {round(s['senior_share'] * 100)}% "
            "of roles senior: heavy demand for a scarce profile; expect premium pay."
        )
    if s["fresh_share"] >= COMPETITIVE_FRESH and s["employers"] >= COMPETITIVE_EMPLOYERS:
        return "Competitive", (
            f"{s['employers']} employers are hiring with {fresh}: many companies chase "
            "the same profile, so pay and ad quality matter."
        )
    return "Favourable", (
        f"{s['employers']} employers and {fresh}: demand is steady rather than heated, "
        "so market-rate pay should attract candidates."
    )
