# Talent Market Scout: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed `ScoutState`. State is grouped by stage:
- **Input:** the raw request.
- **Clarification:** the normalised `HiringRequest`, Q&A and assumptions.
- **Plan:** the `SearchPlan`.
- **Fetching:** postings, rounds, credits and the search log.
- **Analysis:** per-posting facts, stats and the brief.

History lists (Q&A, search log, errors, batch results) use an `operator.add` reducer, so parallel branches merge cleanly.

Nodes:
1. `intake` judges clarity.
2. `clarify` pauses to ask.
3. `plan_search` drafts titles, location and recency.
4. `review_plan` is an optional second pause.
5. `fetch` is a tool-calling loop over the `search_jobs` `@tool`.
6. `broaden` widens the plan, at most twice.
7. `analyse_batch` fans out in parallel with `Send`.
8. `merge_stats` is pure Python.
9. `write_brief` produces Pydantic structured output.

Both required decisions are conditional edges (`route_after_intake`, `route_after_fetch`).

**The main design choice: the LLM reads, Python counts.** The model extracts facts from each posting: relevance, skills, pay stated in the text, seniority. Code computes every count, share and percentile. The brief writer sees only a table of keyed facts, and each insight must cite one key. Code then sets the posting count and confidence tag from that fact, and drops insights that cite unknown keys. The hiring outlook is a fixed rule over four computed signals; the model only words it. So every number traces to posting ids in `postings.json`, and the model can neither invent a statistic nor overstate its confidence.

## Human-in-the-loop

- **Pause 1 (required):** `clarify` calls `interrupt()` with 1–3 questions when the role or location is ambiguous ("Engineer" → which discipline; "Texas" → whole state or a city). `MemorySaver` keeps the run under its `thread_id`. The UI or CLI resumes it with `Command(resume=answers)`, the answers go into `qa`, and the graph routes back to `intake`.
- **Guard in code:** after 2 rounds, or after vague answers ("not sure", "any"), intake picks the most common reading and records "Assumed:" notes instead of asking forever. Tested live: "Engineer, Texas" answered "not sure" / "any" became Software Engineer across all of Texas, with 4 assumptions noted. Clear requests skip the pause.
- **Pause 2 (optional):** `review_plan` takes approve, a direct edit, or free-text feedback, which re-plans.
- The web UI draws the graph live, so the reviewer sees which node is paused and waiting.

## Failure modes (honest)

- **Gpt-oss on Groq makes one tool call per turn**, so my first fetch searched only the main title. I rebuilt fetch as a loop: the model sees each result and decides the next search.
- **Neighbouring roles leaked in.** 18 of 70 "Data Analyst" postings were Business Analyst roles. The prompts now name roles to exclude. A hand check of the new sample's 17 exclusions found 15 correct and 2 real Data Analyst roles wrongly dropped, so relevance needs a labelled evaluation set.
- **The model's outlook was uninformative.** It rated both common roles "Competitive" regardless of the data, so I replaced it with rules. Scarcity counts only if the search stays thin after broadening.
- **The model can miscount in prose.** In one Bangalore brief it wrote that the "top four firms" each had three roles when only three did. Tables and tags come from code, but summary sentences are model text. The prompt now forbids regrouping or recounting, but nothing checks the prose automatically.
- **Noisy data:**
  - Employer names aren't merged ("ABB" and "Abb India Limited"), which inflates the employer count.
  - Pay is rare in India: 2 of 37 Bangalore postings state it, so no band is given below 3 data points.
  - JSearch gives no currency, so it is inferred from the country, with fixed FX rates.
- **Demand side only.** "Hard to fill" reads posting volume and employer competition, not measured candidate scarcity.
- **The strict title match** behind "enough postings?" can undercount and trigger broadening that isn't needed.
- **Runtime limits:**
  - Memory and the model-call counter are in-process, so state is lost on restart and concurrent runs share counts.
  - One run uses about 100k tokens, so Groq's free 200k a day covers about two runs before the Gemini fallback takes over. The brief's model-call counts show when that happens.

## What's next

1. A persistent checkpointer and store (SQLite or Postgres), and per-run token and call tracking through a LangChain callback handler instead of the process-wide counter.
2. An evaluation set of about 30 hand-labelled postings, to measure relevance and skill extraction and to catch prompt regressions. Plus a check that the summary's numbers appear in the fact table.
3. Employer-name normalisation, and a second jobs source behind the same `Posting` model with cross-source dedupe and live FX rates.
4. Candidate-supply signals, so the outlook measures scarcity instead of inferring it.
