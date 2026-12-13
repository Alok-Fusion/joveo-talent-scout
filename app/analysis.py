"""Analysis and brief nodes.

    fetch --> fan_out --Send x N--> analyse_batch (parallel) --> merge_stats --> write_brief --> END

* fan_out splits the postings into batches of BATCH_SIZE and sends each to its own
  analyse_batch run with LangGraph's Send API; the branches run in parallel and their
  results are concatenated by the `batch_results` reducer.
* merge_stats is plain Python: no LLM touches the counts.
* write_brief asks the LLM for a MarketBriefDraft that cites fact keys, then code
  fills the evidence counts and confidence tags and adds the run notes.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from langgraph.config import get_config
from langgraph.store.base import BaseStore
from langgraph.types import Send

from app import config, prompts
from app.llm import structured, usage_for
from app.postings import Posting, is_relevant, requirements_excerpt
from app.schemas import (
    BatchAnalysis,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketBriefDraft,
    PostingFacts,
    Recommendations,
    RunNotes,
)
from app.state import ScoutState
from app.stats import compute_stats, confidence_for, fact_table, outlook_rating, outlook_signals, plural

PREFS_NS = "preferences"


# ---------------------------------------------------------------- fan-out / batches
def fan_out(state: ScoutState):
    """Conditional edge after fetch: one Send per batch, or straight to merge if empty."""
    postings = state.get("postings", [])
    if not postings:
        return "merge_stats"
    req = state["request"]
    size = config.BATCH_SIZE
    return [
        Send(
            "analyse_batch",
            {
                "batch": [p.model_dump(mode="json") for p in postings[i : i + size]],
                "batch_no": i // size + 1,
                "role": req.role,
                "location": req.location,
                "seniority": req.seniority,
            },
        )
        for i in range(0, len(postings), size)
    ]


def _posting_line(p: Posting) -> str:
    pay = (
        f"{p.salary_min}-{p.salary_max} {p.salary_currency}/{p.salary_period}"
        if p.salary_min or p.salary_max
        else "none"
    )
    desc = requirements_excerpt(p.description, config.EXCERPT_CHARS)
    return f"[{p.id}] {p.title} | {p.employer} | {p.location} | API salary: {pay}\n{desc}"


def _extract(payload: dict, batch: list[Posting]) -> dict[str, PostingFacts]:
    result: BatchAnalysis = structured(BatchAnalysis).invoke(
        prompts.ANALYSE.format(
            role=payload["role"],
            location=payload["location"],
            seniority=payload["seniority"],
            postings="\n\n".join(_posting_line(p) for p in batch),
        )
    )
    known = {p.id for p in batch}
    return {f.posting_id: f for f in result.postings if f.posting_id in known}


def analyse_batch(payload: dict) -> dict:
    """Extract per-posting facts for one batch. A failed batch is recorded, not fatal.

    Postings the model skipped get one more try on their own; anything still missing
    falls back to title matching in merge_stats and is reported in the caveats.
    """
    batch = [Posting(**p) for p in payload["batch"]]
    try:
        facts = _extract(payload, batch)
        missing = [p for p in batch if p.id not in facts]
        if missing:
            facts.update(_extract(payload, missing))
    except Exception as exc:  # both models failed: merge falls back to title matching
        return {
            "batch_errors": [
                f"batch {payload['batch_no']} ({len(batch)} postings): {type(exc).__name__}: {str(exc)[:120]}"
            ]
        }
    return {"batch_results": [f.model_dump() for f in facts.values()]}


# ---------------------------------------------------------------- merge
def merge_stats(state: ScoutState) -> dict:
    req, postings = state["request"], state.get("postings", [])
    facts = {f["posting_id"]: PostingFacts(**f) for f in state.get("batch_results", [])}
    title_match = {p.id for p in postings if is_relevant(p.title, state["plan"].title_variants)}
    stats = compute_stats(postings, facts, req.currency.upper(), req.salary_period, title_match)
    stats["postings_analysed_by_llm"] = len(facts)
    stats["search_broadened"] = state.get("fetch_rounds", 1) > 1
    return {"stats": stats}


# ---------------------------------------------------------------- brief
def _caveats(state: ScoutState, stats: dict) -> list[str]:
    out = []
    n, sal = stats["postings_relevant"], stats["salary"]
    if n < config.MIN_POSTINGS:
        out.append(
            f"Thin sample: only {n} relevant postings after "
            f"{state.get('fetch_rounds', 1) - 1} broadened retries; treat findings as directional."
        )
    if n and sal["postings_with_pay"] < config.MIN_PAY_POINTS:
        out.append(
            f"Only {sal['postings_with_pay']} of {n} postings state pay: too few for a salary band, "
            "so none is recommended. Pay figures shown are directional only."
        )
    elif n and sal["share_disclosing_pay_pct"] < 30:
        out.append(f"Only {sal['postings_with_pay']} of {n} postings state pay; the salary band is indicative.")
    conv = sum(v for k, v in sal["sources"].items() if k.endswith("_converted"))
    if conv:
        out.append(f"{conv} salaries were converted to {sal['currency']} with fixed approximate FX rates.")
    if sal["sources"].get("implausible"):
        out.append(
            f"{sal['sources']['implausible']} salary figures were dropped as implausible (likely parsing slips)."
        )
    missing = len(state.get("postings", [])) - stats["postings_analysed_by_llm"]
    if missing > 0:
        out.append(
            f"{missing} postings were not analysed by the LLM; relevance fell back to title matching, no skills counted."
        )
    if any(s.get("cached") for s in state.get("search_log", [])):
        out.append("Some searches were replayed from the local cache of earlier identical API calls.")
    out.append(
        "Pay is annualised from hourly (x2080), daily (x260), weekly (x52) or monthly (x12) figures, "
        "using the midpoint of each posting's range. Currency comes from the posting's country when the API gives none."
    )
    return out


def _fallback_draft(stats: dict, facts: list[dict], req) -> MarketBriefDraft:
    """Deterministic brief when there are no postings or every model call failed."""
    n = stats["postings_relevant"]
    sal = stats["salary"]
    return MarketBriefDraft(
        summary=(
            f"{'No relevant postings were' if n == 0 else 'Only ' + plural(n, 'relevant posting') + (' was' if n == 1 else ' were')} found for {req.role} in {req.location}; "
            "this is too little evidence for a reliable market read."
            if n < config.MIN_POSTINGS
            else f"{n} relevant postings were found for {req.role} in {req.location}. "
            "The narrative brief could not be generated, so the key facts are listed as insights."
        ),
        insights=[
            Insight(
                category=f["key"].split(".")[0]
                if f["key"].split(".")[0] in {"demand", "compensation", "skills", "competition"}
                else "demand",
                finding=f["fact"],
                evidence_key=f["key"],
            )
            for f in facts[:6]
        ],
        recommendations=Recommendations(
            job_title=stats["top_titles"][0][0] if stats["top_titles"] else req.role,
            salary_band_low=sal.get("p25"),
            salary_band_high=sal.get("p75"),
            currency=sal["currency"],
            period=sal["period"],
            top_skills=[s for s, _, _ in stats["skills"][:5]] or ["(no skill data)"],
            rationale="Generated from the computed statistics without the LLM.",
        ),
        hiring_outlook=HiringOutlook(rating=outlook_rating(stats)[0], reason=outlook_rating(stats)[1]),
    )


_WORD_NUMBERS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen twenty".split()
    )
    if i >= 2  # "one" is too often not a count ("one of the ...")
}
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[float]:
    out = set()
    for m in _NUM.findall(text):
        try:
            out.add(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def unverified_numbers(prose: list[str], sources: list[str]) -> list[str]:
    """Numbers the model wrote that appear nowhere in the facts it was given.

    The model may round (32.4% -> 32%) and turn shares into percentages (0.62 -> 62%),
    so those forms count as verified. Years are ignored. Word numbers ("four firms") are
    checked too: that is how a regrouping slip shows up."""
    allowed: set[float] = set()
    for v in _numbers(" ".join(sources)):
        allowed |= {v, round(v), round(v, 1), round(v * 100), round(v * 100, 1)}
    flagged = []
    for text in prose:
        for v in _numbers(text):
            if v not in allowed and not (1990 <= v <= 2100):
                flagged.append(f"{v:g}")
        for word in re.findall(r"[a-z]+", text.lower()):
            if word in _WORD_NUMBERS and _WORD_NUMBERS[word] not in allowed:
                flagged.append(f"'{word}'")
    return sorted(set(flagged))


def write_brief(state: ScoutState, *, store: BaseStore) -> dict:
    req, stats = state["request"], state["stats"]
    facts = fact_table(stats)
    by_key = {f["key"].lower(): f for f in facts}
    errors = list(state.get("api_errors", [])) + list(state.get("batch_errors", []))

    rating, rule_reason = outlook_rating(stats)  # decided by rules, not by the model
    draft = None
    if stats["postings_relevant"] >= 3:
        try:
            draft = structured(MarketBriefDraft).invoke(
                prompts.BRIEF.format(
                    role=req.role,
                    location=req.location,
                    currency=req.currency,
                    period=req.salary_period,
                    min_pay=config.MIN_PAY_POINTS,
                    facts="\n".join(f"- {f['key']} (n={f['n']}): {f['fact']}" for f in facts),
                    titles=stats["top_titles"],
                    signals=json.dumps(outlook_signals(stats)),
                    rating=rating,
                    rule_reason=rule_reason,
                )
            )
        except Exception as exc:
            errors.append(f"brief writer failed, used deterministic brief: {type(exc).__name__}")
    if draft is None:
        draft = _fallback_draft(stats, facts, req)
    else:
        # The model wrote prose around the facts; check every number it used is in them.
        prose = [draft.summary, draft.hiring_outlook.reason, draft.recommendations.rationale]
        prose += [i.finding for i in draft.insights]
        sources = [f["fact"] for f in facts] + [json.dumps(outlook_signals(stats)), rule_reason, req.role]
        bad = unverified_numbers(prose, sources)
        if bad:
            errors.append("numbers in the brief text not found in the facts (check before quoting): " + ", ".join(bad))

    # Evidence counts and confidence come from the fact table, not the model.
    insights = []
    for ins in draft.insights:
        fact = by_key.get(ins.evidence_key.strip().lower())
        if not fact:
            errors.append(f"dropped an insight citing unknown fact '{ins.evidence_key}'")
            continue
        insights.append(
            ins.model_copy(
                update={
                    "evidence_key": fact["key"],
                    "evidence_postings": fact["n"],
                    "confidence": confidence_for(fact["n"], stats["postings_relevant"]),
                }
            )
        )
    if not insights:  # every model insight was untraceable: use the fact table instead
        insights = [
            i.model_copy(
                update={
                    "evidence_postings": by_key[i.evidence_key.lower()]["n"],
                    "confidence": confidence_for(by_key[i.evidence_key.lower()]["n"], stats["postings_relevant"]),
                }
            )
            for i in _fallback_draft(stats, facts, req).insights
        ]

    # The outlook rating is the rule's; keep the model's wording only if it agrees.
    outlook = draft.hiring_outlook
    if outlook.rating != rating:
        errors.append(f"model suggested outlook '{outlook.rating}', rules say '{rating}'; used the rule")
        outlook = HiringOutlook(rating=rating, reason=rule_reason)

    # The salary band must sit inside the observed pay range, else use P25-P75.
    rec, sal = draft.recommendations, stats["salary"]
    if sal.get("median") is None or sal["postings_with_pay"] < config.MIN_PAY_POINTS:
        rec = rec.model_copy(update={"salary_band_low": None, "salary_band_high": None})
    elif not (
        rec.salary_band_low
        and rec.salary_band_high
        and sal["min"] <= rec.salary_band_low <= rec.salary_band_high <= sal["max"]
    ):
        rec = rec.model_copy(update={"salary_band_low": sal["p25"], "salary_band_high": sal["p75"]})
    rec = rec.model_copy(update={"currency": sal["currency"], "period": sal["period"]})
    # With very little evidence the model tends to copy one posting's headline as the title.
    if stats["postings_relevant"] < config.MIN_POSTINGS or len(rec.job_title) > 60:
        rec = rec.model_copy(update={"job_title": req.role})

    brief = MarketBrief(
        summary=draft.summary,
        hiring_outlook=outlook,
        insights=insights,
        recommendations=rec,
        role=req.role,
        location=req.location,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        run_notes=RunNotes(
            questions_asked=state.get("qa", []),
            assumptions=state.get("assumptions", []),
            searches=state.get("search_log", []),
            postings_fetched=stats["postings_fetched"],
            postings_analysed=stats["postings_analysed_by_llm"],
            postings_relevant=stats["postings_relevant"],
            broaden_retries=state.get("broaden_notes", []),
            api_credits_used=state.get("credits_used", 0),
            llm_calls=usage_for(get_config().get("configurable", {}).get("thread_id", "unknown")),
            errors=errors,
            data_caveats=_caveats(state, stats),
        ),
        stats={k: v for k, v in stats.items() if k != "relevant_ids"},
    )

    # Long-term memory: remember a currency the user explicitly asked for.
    if state.get("stated_currency"):
        store.put(
            (PREFS_NS, state.get("user_id", "default")), "defaults", {"currency": state["stated_currency"].upper()}
        )

    return {"brief": brief, "brief_markdown": render_markdown(brief)}


# ---------------------------------------------------------------- output
def _money(v: float | None) -> str:
    return "n/a" if v is None else f"{v:,.0f}"


def render_markdown(b: MarketBrief) -> str:
    rn, rec, s = b.run_notes, b.recommendations, b.stats
    lines = [
        f"# Talent market brief: {b.role}, {b.location}",
        f"_Generated {b.generated_at} from {rn.postings_relevant} relevant job postings "
        f"({rn.postings_fetched} fetched)._",
        "",
        "## Summary",
        b.summary,
        "",
        f"## Hiring outlook: **{b.hiring_outlook.rating}**",
        b.hiring_outlook.reason,
        "",
        "## Insights",
        "| # | Area | Finding | Postings | Confidence |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {i} | {x.category} | {x.finding} | {x.evidence_postings} | {x.confidence} |"
        for i, x in enumerate(b.insights, 1)
    ]
    lines += [
        "",
        "## Recommendations",
        f"- **Job title:** {rec.job_title}",
        f"- **Salary band:** {_money(rec.salary_band_low)} - {_money(rec.salary_band_high)} "
        f"{rec.currency} per {rec.period}"
        if rec.salary_band_low
        else "- **Salary band:** not recommended: too few postings state pay (see caveats)",
        f"- **Lead the JD with:** {', '.join(rec.top_skills)}",
        f"- **Why:** {rec.rationale}",
        "",
        "## Key numbers",
    ]
    sal = s["salary"]
    if sal.get("median") is not None:
        lines.append(
            f"- Pay ({sal['currency']}/{sal['period']}, {sal['postings_with_pay']} posting(s)): "
            f"median {_money(sal['median'])}, middle 50% {_money(sal['p25'])}-{_money(sal['p75'])}"
        )
    lines.append(f"- Pay disclosed in {sal['share_disclosing_pay_pct']}% of postings")
    lines.append(f"- Posted in last 7 days: {s['recency']['posted_last_7_days']} of {s['recency']['with_date']}")
    lines.append("- Top employers: " + (", ".join(f"{e} ({c})" for e, c in s["employers"]["top"][:5]) or "none"))
    lines.append("- Top skills: " + (", ".join(f"{k} ({c})" for k, c, _ in s["skills"][:10]) or "none"))
    lines += ["", "## Run notes"]
    if rn.questions_asked:
        lines.append("**Questions asked**")
        lines += [f"- Q: {q.question}\n  A: {q.answer}" for q in rn.questions_asked]
    else:
        lines.append("- No clarifying questions were needed.")
    lines.append("- Searches: " + "; ".join(f'"{x["query"]}" ({x["returned"]} results)' for x in rn.searches))
    lines.append(
        f"- Postings analysed: {rn.postings_analysed} of {rn.postings_fetched}; "
        f"relevant: {rn.postings_relevant}; API credits used: {rn.api_credits_used}"
    )
    lines += [f"- Broadened: {x}" for x in rn.broaden_retries]
    lines += [f"- Assumption: {x}" for x in rn.assumptions]
    lines += [f"- Caveat: {x}" for x in rn.data_caveats]
    if rn.llm_calls:
        lines.append("- Model calls: " + ", ".join(f"{k} x{v}" for k, v in rn.llm_calls.items()))
    lines += [f"- Error handled: {x}" for x in rn.errors]
    lines += [
        "",
        "_Confidence: High = 30+ postings behind the finding; Medium = 10-29; Low = under 10 "
        "(High is capped at Medium when the whole sample is under 20)._",
    ]
    return "\n".join(lines) + "\n"


def save_brief(state: ScoutState, folder: Path, postings_too: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(state["brief"].model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    if postings_too:  # the evidence: every number in the brief traces back to these
        ids = set(state["stats"].get("relevant_ids", []))
        facts = {f["posting_id"]: f for f in state.get("batch_results", [])}
        rows = [
            {
                "relevant": p.id in ids,
                **p.model_dump(mode="json", exclude={"description"}),
                "skills": facts.get(p.id, {}).get("skills", []),
                "pay_in_text": facts.get(p.id, {}).get("salary"),
            }
            for p in state.get("postings", [])
        ]
        (folder / "postings.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
