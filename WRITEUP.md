# Talent Market Scout: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed `ScoutState`. State is split by stage:
- **Input:** raw request, user id, review flag.
- **Clarification:** the normalised `HiringRequest`, pending questions, Q&A, assumptions.
- **Plan:** the `SearchPlan`.
- **Fetching:** postings, relevant count, fetch rounds, credits used, search log.
- **Analysis:** per-posting facts, stats, the brief.

Lists that keep a history (Q&A, search log, errors, batch results) use an `operator.add` reducer, so nodes only return new items and parallel branches merge cleanly.

Nodes run in this order:
1. `intake` normalises the request and judges whether it is clear.
2. `clarify` pauses to ask.
3. `plan_search` drafts title variants, location and recency.
4. `review_plan` is an optional second pause.
5. `fetch` is a tool-calling loop over the `search_jobs` tool.
6. `broaden` widens the plan.
7. `analyse_batch` runs in parallel through `Send`.
8. `merge_stats` is pure Python.
9. `write_brief` produces Pydantic structured output.

Both required decisions are routing functions on conditional edges (`route_after_intake`, `route_after_fetch`), so every branch shows up in the compiled graph.

**The main design choice: the LLM reads, Python counts.** The model extracts facts from each posting (relevance, skills, pay stated in the text, seniority), and code computes every count, share and percentile. The brief writer only sees a table of keyed facts. Each insight must cite one key, and code then sets the posting count and confidence from that fact. I chose this so that every number traces to posting ids in `postings.json`, and the model can neither invent a statistic nor overstate its confidence.

## Human-in-the-loop

- **Pause 1 (required):** `clarify` calls `interrupt()` with 1–3 questions when intake finds the role or location ambiguous ("Engineer" → which discipline; "Texas" → whole state or a city). The `MemorySaver` checkpointer saves the run under its `thread_id`. The UI or CLI shows the questions and resumes with `Command(resume=answers)` on the same thread. LangGraph re-runs `clarify` from the top, `interrupt()` returns the answers, and they go into `qa` before routing back to `intake`.
- **Guard in code:** after 2 rounds, or a vague answer ("not sure"), intake must pick the most common reading and record it as an "Assumed:" note instead of asking forever. Clear requests skip the pause entirely.
- **Pause 2 (optional):** `review_plan` accepts "approve", a direct edit of the plan fields, or free-text feedback, which sends the plan back to `plan_search`.

## Failure modes (honest)

- **Gpt-oss on Groq makes only one tool call per turn.** My first fetch was a single model turn, so it searched only the main title. I found this in testing and rebuilt fetch as a loop where the model sees each result and decides the next search.
- **Neighbouring roles leaked in (fixed).** An earlier Data Analyst plan added "Business Analyst", and 18 of 70 "relevant" postings were BA roles. The plan and relevance prompts now list neighbouring roles to exclude. In the regenerated sample, 17 of 54 postings were excluded. Checking them by hand, 15 were right (accounting and reporting analysts, data scientists), but 2 genuine Data Analyst roles that mention ML were wrongly dropped, and one "Business Analyst (Data Analysis)" was kept. So the stricter prompt traded a few false positives for a few false negatives. A labelled evaluation set (see What's next) is the real fix.
- **The outlook used to be the model's call.** Both common roles came back "Competitive" whatever the data said. It is now a fixed rule over four computed signals, and the model only words it. A later bug, where a small but unbroadened sample was rated "Hard to fill", is also fixed: scarcity now needs a search that stayed thin even after broadening.
- **Skill variants were split** ("Spark" and "spark" counted separately). They now merge through a normalised key plus the alias table.
- **Pay data is thin and partly guessed.** Only 2 of 37 Bangalore postings stated pay. JSearch gives no currency, so it is inferred from the country, and FX rates are fixed approximations. Small-sample pay is tagged Low, and no band is given below 3 data points, but a median from a handful of postings is still noisy.
- **"Hard to fill" is inferred from demand only.** There is no candidate-side data, so the outlook reads posting volume and employer competition, not real talent scarcity.
- **The "enough postings?" check uses strict title matching,** which can undercount and trigger broadening that isn't needed.
- **Some ambiguity goes unnoticed.** The model sometimes judges a request clear that a human would question.
- **Memory is in-process.** Paused runs and saved preferences are lost on restart.
- **Free model quotas run out fast.** One run uses about 100k tokens, mostly in analysis batches, so Groq's free 200k-a-day limit covers about two runs. After that, everything goes to the Gemini fallback, which the per-run model-call counts in the brief make visible.

## What's next

1. A persistent checkpointer and store (SQLite or Postgres), so pauses and preferences survive restarts and deploys.
2. Candidate-supply signals (profile counts, application volumes) so the outlook measures scarcity rather than guessing it.
3. A second jobs source (Jooble or Careerjet) behind the same `Posting` model, with fallback and cross-source dedupe, plus live FX rates.
4. An evaluation set: about 30 hand-labelled postings to measure skill-extraction and relevance accuracy, and regression tests for the prompts.
5. Brief comparisons over time (this month against last) and per-city comparisons for multi-location hiring.
