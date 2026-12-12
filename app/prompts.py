"""All prompts in one place, so they can be read and tuned without touching graph code."""

INTAKE = """You turn a recruiter's hiring request into a precise job-market search.

Request: {raw_request}
Clarifying Q&A so far: {qa}
Saved user preferences: {prefs}
Clarifying rounds already used: {rounds} of {max_rounds}

Decide if the request is CLEAR enough to search job postings for:
- Role is clear only if it names ONE job family. "Engineer", "Manager", "Analyst",
  "Consultant" alone are ambiguous (software? civil? mechanical? data? business?).
  "Data Analyst", "Civil Engineer", "Java Developer" are clear.
- Location is clear only if it resolves to ONE search area. A big region where the
  user may mean one city ("Texas", "California", "Maharashtra") is ambiguous
  unless the user said they want the whole region. A city ("Bangalore", "Austin")
  or "remote in <country>" is clear. A missing location is ambiguous.
- Seniority, work mode, currency are OPTIONAL. Never ask about them alone; fill
  defaults and list them as assumptions: seniority "any", work_mode "any",
  salary_period "year", currency = the saved preference if there is one, else the
  location's currency. Set stated_currency only if the user explicitly named a currency.

If unclear, write 1-3 short questions, each offering concrete options, e.g.
"Which kind of engineer: software, civil, mechanical, electrical, or other?".
Ask only about what is unclear. If the Q&A already answers something, use it.

If rounds used == max rounds, or an answer is vague ("any", "not sure", "whatever"),
set is_clear=true anyway: pick the most common interpretation (e.g. Software Engineer;
the region's largest job market city, or the whole region) and state the choice as an
assumption beginning "Assumed:".
"""

PLAN = """Draft a job-postings search plan for this hiring request.

Request: {request}
User feedback on the previous plan (apply it exactly if present): {feedback}

Rules:
- title_variants: 2-4 titles employers really post for this role (main title first).
  Each variant must use DIFFERENT words, not just a seniority prefix: "Junior Data
  Analyst" adds nothing to "Data Analyst" (the search already returns all levels).
  Good: "Data Analyst", "Business Data Analyst", "Analytics Analyst". Put a seniority
  word only in the main title, and only if the user set seniority. Do not drift to
  other roles (a Data Analyst plan must not include "Data Scientist").
- location: the city or region as it would be typed into a job search.
- date_posted: "month". target_postings: 40-80 for common roles, 20-40 for niche ones.
- remote_only only if the user asked for remote work.
"""

FETCH = """You gather live job postings with the search_jobs tool.

Plan: {plan}
Fetch round: {round} (1 = first search; higher = broadened search)
Already tried: {tried}
Title variants NOT yet searched with these settings: {untried}
Unique relevant postings so far: {relevant} (aim for {target})
API credits left this run: {credits_left} (each page costs 1)

Search now with search_jobs. After each call you will see what it found, and you can
call it again. Work through the titles that are NOT yet searched, one call each,
query = "<title> in <location>":
- num_pages: 2-3 for the main title, 1 for each other title; stay within the credits left.
- Stop (reply with no tool call) when every useful title has been searched, or you
  already have the target number of relevant postings, or credits run out.
"""

BROADEN = """A job search found too few relevant postings. Widen the plan.

Request: {request}
Current plan: {plan}
Searches so far: {tried}
Relevant postings found: {relevant} (need at least {min_postings})
This is broadening retry {retry} of {max_retries}.

Widen it with the smallest step that is likely to work, in this order of preference:
1. date_posted -> "all" if it is not already;
2. add 1-2 closely related titles employers use for the same work;
3. widen the location (city -> its state/region or metro area, region -> country).
Keep the same job family. Explain the change in `rationale`.
"""

ANALYSE = """You extract facts from job postings for a market analysis of: {role} in {location}
(seniority wanted: {seniority}).

For EVERY posting below return one entry with its exact posting_id:
- relevant: true if the job is this role (same job family; any seniority unless one was
  requested). Recruiter spam, unrelated roles (e.g. Data Scientist for a Data Analyst
  search, sales roles for an engineer search) -> false.
- skills: up to 15 concrete skills/tools/certifications the posting asks for, in
  canonical form ("PostgreSQL" not "Postgres", "Power BI", "Excel", "AWS").
  No vague traits ("hard-working"). List each skill once.
- salary: ONLY if pay appears in the text (ignore the API salary line). Give full
  numbers: "6-9 LPA" -> min 600000 max 900000 INR year; "$45/hr" -> 45 USD hour;
  "50k-60k per month" -> 50000/60000 month. Otherwise null. Never guess.
- seniority: from title/years of experience: entry (0-2y), mid (2-5y), senior (5+y), lead.

POSTINGS:
{postings}
"""

BRIEF = """You are a talent-market analyst writing a brief a customer success manager can hand
to a client hiring for: {role} in {location}.

FACTS (computed from the postings; the only numbers you may use):
{facts}

Most common relevant titles: {titles}
Outlook signals: {signals}

Write:
- summary: 2-3 sentences, specific, with numbers from FACTS.
- insights: 4-7 findings across demand, compensation, skills and competition; prefer
  findings a client can act on over trivia (skip "0% remote" unless remote matters). Each
  cites exactly one FACTS key in evidence_key (copied exactly, e.g. "skills.SQL") and
  quotes its numbers. No number that is not in FACTS. If pay data is thin, say so.
- recommendations: job_title = the plain title most of the relevant postings use
  (e.g. "Software Engineer"), with a seniority word only if the user asked for one;
  never a niche variant built from one employer's ad; salary band from the pay facts
  (usually P25-P75, or median-P75 if the market is competitive) in {currency} per
  {period}, or null if fewer than {min_pay} postings state pay; 3-6 top skills to lead the JD with, taken
  from the skills facts, most requested first; a short rationale.
- hiring_outlook: exactly one of Favourable / Competitive / Hard to fill, with a
  one-line reason that quotes at least two signal numbers (not the definition):
  Favourable = few employers competing, steady volume, pay at market;
  Competitive = many employers chasing the same profile, fresh postings;
  Hard to fill = very few postings for a specialised skill set, or a premium-pay niche.
Leave evidence_postings and confidence at their defaults; code fills them.
"""
