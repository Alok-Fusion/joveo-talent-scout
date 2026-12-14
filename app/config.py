"""Settings read once from the environment (.env)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY", "")
JSEARCH_HOST = "jsearch.p.rapidapi.com"
JSEARCH_URL = f"https://{JSEARCH_HOST}/search-v2"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Replay saved jobs-API responses when the same request was made before.
JOBS_USE_CACHE = _bool("JOBS_USE_CACHE", True)
JOBS_CACHE_HOURS = float(os.getenv("JOBS_CACHE_HOURS", "24"))  # older cached responses are refetched
# Serverless hosts (Vercel) have a read-only project folder; only /tmp is writable there.
CACHE_DIR = Path("/tmp/jobs-cache") if os.getenv("VERCEL") else ROOT / ".cache" / "jobs"

# Agent limits, kept here so they are easy to explain and tune.
MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", "20"))  # "enough postings" threshold
MAX_BROADEN_RETRIES = 2  # the spec's "at most twice"
MAX_API_CALLS_PER_RUN = int(os.getenv("MAX_API_CALLS_PER_RUN", "12"))  # protects the 200/month quota
MAX_PAGES_PER_CALL = 3  # one JSearch page = 10 jobs = 1 request credit
MIN_PAY_POINTS = 3  # fewer postings with pay than this -> no salary band
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "15"))  # postings per LLM analysis batch
DESCRIPTION_CHARS = 8000  # description text kept per posting
EXCERPT_CHARS = 2000  # requirements-focused excerpt sent to the LLM per posting
