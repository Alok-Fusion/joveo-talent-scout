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
  If you used a saved preference, add the assumption "Currency <X> from your saved preference".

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
  Good: "Data Analyst", "Data Analytics Specialist", "Reporting Analyst". Put a seniority
  word only in the main title, and only if the user set seniority.
- Every variant must be the SAME job under another name, never a neighbouring role
  with different day-to-day work. Data Analyst must not include Business Analyst
  (requirements/process work), Data Scientist or Data Engineer. Software Engineer must
  not include QA, DevOps or IT Support. When unsure, leave the variant out: fewer,
  exact titles beat more, loose ones.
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
- relevant: true only if the job's main day-to-day work IS this role (any seniority
  unless one was requested). Judge by the duties in the text, not by the search that
  found it or a keyword in the title. Neighbouring roles are false: for Data Analyst,
  a Business Analyst gathering requirements, a Data Scientist building models or a
  Data Engineer building pipelines is false; for Software Engineer, QA, DevOps or IT
  support is false. Recruiter spam or unrelated roles are false. If a title says
  "Business/Data Analyst" and the duties are mostly SQL, reporting and dashboards, true.
  Judge the MAIN work, not every tool mentioned: a Data Analyst job that also uses some
  ML or Python is still true; it is a Data Scientist job only if building models is
  the main work.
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
  Quote exact numbers and employer/skill names from FACTS; never regroup or recount
  items yourself (do not write "the top four firms each post three roles" unless a
  FACTS line says exactly that).
- recommendations: job_title = the plain title most of the relevant postings use
  (e.g. "Software Engineer"), with a seniority word only if the user asked for one;
  never a niche variant built from one employer's ad; salary band from the pay facts
  (usually P25-P75, or median-P75 if the market is competitive) in {currency} per
  {period}, or null if fewer than {min_pay} postings state pay; 3-6 top skills to lead the JD with, taken
  from the skills facts, most requested first; a short rationale.
- hiring_outlook: the rating has already been decided by fixed rules from the signals:
  rating = "{rating}" (rule's reason: {rule_reason}). Use exactly that rating. Write a
  one-line reason in your own words that quotes at least two of the signal numbers,
  and keep the summary consistent with it.
Leave evidence_postings and confidence at their defaults; code fills them.
"""
