# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain**. It turns a hiring request such as *"Data Analyst, Bangalore"* or *"Engineer, Texas"* into a short, evidence-backed talent market brief. The brief covers how many jobs are open, what they pay, which skills employers want, and how hard the role will be to hire for.

The agent asks the user when the request is unclear, searches live job postings through a tool the model calls itself, and analyses them in parallel batches. It returns the brief as JSON and as Markdown. Every number in the brief is computed in Python from the fetched postings, and those postings are saved next to the brief.

- **Sample runs:** [samples/](samples/)

---

## What it does

```
"Engineer, Texas"
   │
   ▼  intake ── unclear ──►  PAUSE: "Which kind of engineer? Whole state or one city?"
   │                          user: "Software" / "Austin"  ──► intake again ──► clear
   ▼
plan_search ──► (optional PAUSE: approve or edit the search plan)
   ▼
fetch  ── the model calls search_jobs once per title variant, sees each result, decides when to stop
   │
   ├── fewer than 20 relevant postings and retries left ──► broaden (recency → titles → geography) ──► fetch
   ▼
analyse_batch × N  (parallel, LangGraph Send; 15 postings per batch)
   ▼
merge_stats  (plain Python: counts, percentiles, skill frequencies)
   ▼
write_brief  (Pydantic structured output; evidence counts and confidence set by code)
   ▼
brief.json + brief.md
```

The compiled graph (`GET /api/graph` returns it live):

```mermaid
graph TD;
  __start__ --> intake;
  intake -.->|unclear| clarify;
  intake -.->|clear| plan_search;
  clarify -->|resume with answers| intake;
  plan_search -.->|review on| review_plan;
  plan_search -.->|review off| fetch;
  review_plan -.->|feedback| plan_search;
  review_plan -.->|approved / edited| fetch;
  fetch -.->|too few, retries left| broaden;
  broaden --> fetch;
  fetch -.->|Send x N| analyse_batch;
  fetch -.->|no postings| merge_stats;
  analyse_batch --> merge_stats;
  merge_stats --> write_brief;
  write_brief --> __end__;
```

## How it meets the brief

| Requirement | Where |
|---|---|
| `StateGraph` with a typed state schema | [app/state.py](app/state.py): `ScoutState`, every field commented |
| Pause with `interrupt()`, resume with `Command(resume=...)` | `clarify` and `review_plan` in [app/graph.py](app/graph.py) |
| Checkpointer so a paused run resumes on the same thread | `MemorySaver` in `build_graph()`; the thread id is shared by the UI and CLI |
| Conditional edges for both decisions | `route_after_intake` (clarify or skip), `route_after_fetch` (enough postings or broaden, at most 2 retries) |
| Jobs API as a `@tool` bound to the model | `search_jobs` in [app/tools.py](app/tools.py), bound in `fetch` |
| Brief produced through Pydantic models | `MarketBriefDraft` / `MarketBrief` in [app/schemas.py](app/schemas.py) via `with_structured_output` |
| Extra: web UI that handles both pauses | [static/index.html](static/index.html) and [app/main.py](app/main.py): streams progress and draws the graph live (below) |
| Extra: second pause to approve or edit the plan | `review_plan` (tick "Let me review the search plan", or `--review-plan`) |
| Extra: parallel batch analysis with `Send` | `fan_out` / `analyse_batch` in [app/analysis.py](app/analysis.py) |
| Extra: retries and a fallback model on malformed output | [app/llm.py](app/llm.py): retry, then Groq → Gemini |
| Stretch: long-term memory with a LangGraph `Store` | `write_brief` saves a currency the user asked for; `intake` reads it on later runs |

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/Alok-Fusion/joveo-talent-scout.git
cd joveo-talent-scout
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
copy .env.example .env          # Windows  (cp on macOS / Linux)
```

Fill in `.env`:

| Key | Where to get it |
|---|---|
| `RAPIDAPI_KEY` | rapidapi.com → subscribe to **JSearch** (OpenWeb Ninja), free Basic plan: 200 requests a month, hard limit |
| `GROQ_API_KEY` | console.groq.com (free). Model: `openai/gpt-oss-120b` |
| `GEMINI_API_KEY` | aistudio.google.com (free). Fallback model: `gemini-2.5-flash` |

Either LLM key is enough to run. With both, Gemini takes over whenever Groq fails.

**Why JSearch and not Adzuna:** Adzuna asked for a card at sign-up. JSearch is a public API that aggregates Google for Jobs, so it covers India and the US for every kind of role, not just tech.

## Run

**Web UI** (handles both pauses in the browser):

```bash
uvicorn app.main:app --port 8000
```
Open http://localhost:8000, type a request, and optionally tick *Review the search plan*.

The page has two halves:
- **Left: the agent graph, drawn live.** It is the same `StateGraph` as above. Nodes turn green as they finish, and the running node is highlighted. `clarify` and `review_plan` (dashed) turn amber while the run waits for you. `analyse_batch` shows how many parallel `Send` batches ran. Hover a node to see what it does. Below it is a step-by-step log streamed from the server.
- **Right: the brief.** It has:
  - KPI tiles (relevant postings, employers, share posted in the last 7 days, share stating pay)
  - the outlook with its reason
  - the recommendation
  - a pay range chart (min, middle 50%, median, max)
  - bar charts for skills and employers
  - insight cards with their confidence tags
  - the run notes, and JSON / Markdown downloads

**CLI:**

```bash
python -m app.cli "Data Analyst, Bangalore"
python -m app.cli "Engineer, Texas"                      # asks its questions in the terminal
python -m app.cli "Engineer, Texas" --review-plan        # also pauses on the search plan
python -m app.cli "Engineer, Texas" --answers "Software" "Austin" --save samples/02-ambiguous-engineer-texas
```

`--save` writes `brief.json`, `brief.md`, `questions.json` and `postings.json`, the postings being the evidence behind every number.

**Tests** (offline: the LLM and jobs API are faked, so they test the graph logic and cost nothing):

```bash
pytest -q        # 30 tests, about half a second
ruff check app tests
```

## Samples

| Folder | Request | Shows |
|---|---|---|
| [01-clear-data-analyst-bangalore](samples/01-clear-data-analyst-bangalore/brief.md) | Data Analyst, Bangalore | Clear request, goes straight through. 37 relevant of 54 fetched (Business Analyst and other neighbouring roles are now excluded), SQL and Power BI each in 32%, rated Competitive. Only 2 postings state pay, so no band is given |
| [02-ambiguous-engineer-texas](samples/02-ambiguous-engineer-texas/brief.md) | Engineer, Texas | Clarifying pause with 2 questions (discipline; whole state or a city), answered "Software" / "Austin". 31 relevant postings, Java in 36%, band $182.8k–$200.2k from 6 postings that state pay |
| [03-edge-niche-marine-biologist-nagpur](samples/03-edge-niche-marine-biologist-nagpur/brief.md) | Marine Biologist, Nagpur | Edge case: almost no postings. Broadens twice (all dates, extra titles, then Maharashtra), finds 1 relevant posting of 5, and says the evidence is too thin. No salary band from 1 data point; rated Hard to fill |

## Design decisions

**1. The LLM extracts facts; Python counts.** Each posting goes to the model once, which returns relevance, skills, pay stated in the text, and seniority as Pydantic `PostingFacts`. All counts, shares, medians and percentiles are computed in [app/stats.py](app/stats.py). That is what makes the numbers traceable: each one is a count over posting ids in `postings.json`.

**2. Insights must cite a fact, and code assigns confidence.** The brief writer receives a fact table (for example `skills.SQL (n=27): SQL is requested in 27 of 70 postings`) and every insight must name a fact key. Code then sets `evidence_postings` from that fact, sets the confidence tag, and drops any insight that cites a fact that doesn't exist. The model never sets its own confidence.

**3. Confidence thresholds** depend on how many postings back the finding:

| Tag | Rule | Why |
|---|---|---|
| High | 30 or more postings | about ±18 percentage points of error on a share at 95% confidence |
| Medium | 10–29 postings | about ±18–31 points: share with a caveat |
| Low | under 10 postings | about ±31 points or worse: directional only |

High is capped at Medium when the whole sample is under 20 postings.

**4. Pay normalisation.**
- **Source:** the API's structured salary is used first. Otherwise it's pay the model found in the text ("6–9 LPA" → 600,000–900,000 INR a year).
- **One period:** hourly figures are multiplied by 2080, daily by 260, weekly by 52, monthly by 12. Each posting contributes the midpoint of its range.
- **One currency:** conversion uses fixed approximate FX rates, and every conversion is flagged in the caveats.
- **Implausible figures** are dropped and counted, for example "6" that really meant 6 lakh.
- **No salary band** is recommended when fewer than 3 postings state pay.

**5. Skills** are counted once per posting, after merging spelling variants. The model is asked for canonical names, and then code builds a merge key: lower case, punctuation stripped, "-ise" spelled "-ize", a trailing "skills" removed, then an alias table (Postgres → PostgreSQL, MS Excel → Excel, k8s → Kubernetes, ...). So "Spark", "spark" and "Apache Spark", or "Data Visualisation" and "data visualization skills", count as one skill, shown under the most common spelling.

**5b. The hiring outlook is a rule, not the model's opinion.** [app/stats.py](app/stats.py) `outlook_rating()` decides it from four signals: relevant postings, the share posted in the last 7 days, distinct employers, and the share of senior roles. The model only writes the wording, and if it suggests a different rating the rule wins and the run notes say so.

| Rating | Rule (first match wins) |
|---|---|
| Hard to fill | under 20 relevant postings **even after broadening** (a niche role or small market) |
| Hard to fill | 60%+ posted this week, 40+ employers, and 50%+ senior roles (heavy demand for a scarce profile) |
| Competitive | 40%+ posted this week and 15+ employers |
| Favourable | everything else (steady, not heated, demand) |

A small sample from a search that was never broadened does not count as scarcity. It only lowers the confidence tags.

**5c. Model calls are counted.** Every LLM call goes through a counter in [app/llm.py](app/llm.py), and the brief's run notes list calls per model, for example `groq:openai/gpt-oss-120b ×1, gemini:gemini-2.5-flash ×13`. That makes fallbacks visible. The committed samples were generated after Groq's free daily token limit ran out, so most of their calls went to the Gemini fallback. Counts are kept per run, keyed by the LangGraph `thread_id` (LangGraph passes it down to every model call a node makes), so two people using the server at once never mix counts.

**6. Fetch is a tool-calling loop, not a single call.** Testing showed gpt-oss on Groq returns only one tool call per turn, even with parallel calls enabled, so the agent was searching only the main title. Now the model searches, reads a short summary (new postings, relevant so far, credits left, titles not yet searched), and decides whether to search again or stop. Code keeps the guard rails: the plan fixes country, recency and remote; the same query is never searched twice; and a run spends at most 12 API credits.

**7. Relevance is checked twice.** The "enough postings?" decision uses a cheap title match (it runs before analysis). The brief uses the model's per-posting judgement, so an ad titled "Analyst – MDM Data Steward" can still count as a Data Analyst job.

**8. Failures degrade, they don't crash.**

| Failure | What happens |
|---|---|
| Jobs API rate limit (429) | Waits for the time the API asks (`Retry-After`), then retries |
| Server error or timeout | Retries after 2s, then 4s; after 3 attempts the tool returns an error message the model sees and the brief lists |
| One analysis batch fails | Those postings fall back to title matching, and the brief says so |
| Brief writer fails on both models | A brief is built directly from the fact table |
| Repeat searches | Served from a disk cache for 24 hours (`JOBS_CACHE_HOURS`) to save credits; the brief says when data came from the cache |

## Project layout

```
app/
  graph.py      StateGraph: nodes, routing functions, build_graph()
  state.py      ScoutState (typed graph state)
  schemas.py    Pydantic models the LLM fills (request, plan, per-posting facts, brief)
  prompts.py    every prompt in one place
  tools.py      search_jobs @tool (content for the model, postings as artifact)
  jobs_api.py   JSearch client: retries, backoff, disk cache
  postings.py   Posting model, cleaning, dedupe, title relevance
  analysis.py   Send fan-out, batch analysis, merge, brief writer, Markdown
  stats.py      pay normalisation, skill aliases, statistics, confidence rules
  llm.py        Groq → Gemini fallback with retries
  runner.py     start/resume runs and stream progress (shared by web + CLI)
  main.py       FastAPI app
  cli.py        terminal runner
static/index.html   web UI
samples/            two required runs and one edge case
tests/              offline tests (graph routing, pauses, edge cases, stats)
```

## Known limitations

- **Demand side only.** The data is job postings, not candidates. "Hard to fill" really means "few postings" or "many employers competing", not measured talent scarcity.
- **Pay is often missing,** especially in India (2 of 37 Bangalore postings in the sample). Bands from small samples are tagged Low, and no band is given below 3 data points.
- **Currency is inferred** from the posting's country because JSearch doesn't give one. FX rates are fixed approximations.
- **Neighbouring roles:** fixed after an earlier version let Business Analyst postings into the Data Analyst brief (18 of 70). The plan and relevance prompts now name the neighbouring roles to exclude. A hand check of all 17 exclusions in the new sample found every one correct. The two that looked wrong, Danaher "Data Analyst" ads, turned out to be ML-pipeline jobs (TensorFlow, SageMaker, model training). Relevance is still a model judgement, not a rule.
- **Free LLM quotas are small.** Each run sends about 10 analysis batches of roughly 9k tokens. Groq's free tier allows 200k tokens a day, so that is a few full runs before everything goes to Gemini, which has its own daily cap. When both are exhausted, the run stops with a clear "rate-limited" message and keeps its state.
- **The title-match relevance** used for the "enough postings?" decision is strict: it needs every core word of a planned title, so it can undercount and trigger broadening that isn't needed.
- **Memory doesn't persist across restarts.** `MemorySaver` and `InMemoryStore` live in the server process, so paused runs and saved preferences are lost on restart. A Postgres or SQLite checkpointer and store would fix that.
- **Free-tier limits:** JSearch allows 200 requests a month, and each run is capped at 12. Very large markets are sampled, not counted in full.
- **Employer names are merged conservatively.** Legal-form and country words are dropped before counting, so "ABB", "ABB Ltd." and "Abb India Limited" count as one employer. Different brand spellings ("Amazon" and "Amazon.com Services") still count as two.
- **Prose is checked, not corrected.** Tables, tags and counts come from code, but the summary sentences are model text. After the brief is written, code pulls every number (including words like "four") out of the summary, insights and rationale. Any number not found in the facts it was given is listed in the run notes as "check before quoting". It flags; it doesn't rewrite. Both committed samples pass with nothing flagged.
- **The web UI has no login.** The user id for remembered preferences is a random id kept in the browser.

## Security

API keys live only in `.env`, which git ignores. `.env.example` holds placeholders. The assessment document is not in this repo.
