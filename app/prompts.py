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
  defaults (seniority "any", work_mode "any", currency of the location's country,
  salary_period "year", or the saved preference if present) and list them as assumptions.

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
Unique relevant postings so far: {relevant} (aim for {target})
API credits left this run: {credits_left} (each page costs 1)

Make the search_jobs calls for this round now, in one response:
- One call per title variant you still need, query = "<title> in <location>".
- Use num_pages 2-3 for the main title and 1 for the others; stay within the credits left.
- Use the plan's country code and date_posted. Do not repeat a query already tried
  with the same settings.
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
