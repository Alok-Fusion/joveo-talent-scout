"""Command-line runner. Pauses in the terminal when the agent asks a question.

python -m app.cli "Data Analyst, Bangalore"
python -m app.cli "Engineer, Texas" --review-plan --save samples/engineer-texas
python -m app.cli "Engineer, Texas" --answers "Software" "Austin"   # non-interactive
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.analysis import save_brief
from app.runner import final_state, stream_run


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Talent Market Scout")
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--user", default="cli", help="user id for remembered preferences")
    ap.add_argument("--answers", nargs="*", help="pre-supplied answers to clarifying questions")
    ap.add_argument("--save", help="folder to write brief.json, brief.md, postings.json, questions.json")
    args = ap.parse_args()

    queued = list(args.answers or [])
    transcript: list[dict] = []
    kwargs: dict = {"request": args.request, "user_id": args.user, "review_plan": args.review_plan}
    thread_id = None

    while True:
        result = None
        for ev in stream_run(thread_id=thread_id, **kwargs):
            if ev["type"] == "thread":
                thread_id = ev["thread_id"]
            elif ev["type"] == "progress":
                print(f"  [{ev['node']}] {ev['message']}")
            elif ev["type"] == "error":
                print(f"ERROR: {ev['message']}")
                return 1
            else:
                result = ev
        if result is None:
            return 1

        if result["type"] == "interrupt" and result["kind"] == "clarify":
            print("\nThe agent needs a few details:")
            answers = []
            for q in result["questions"]:
                a = queued.pop(0) if queued else input(f"  {q}\n  > ").strip()
                if queued or args.answers:
                    print(f"  {q}\n  > {a}")
                answers.append(a)
                transcript.append({"question": q, "answer": a})
            kwargs = {"resume": answers}
        elif result["type"] == "interrupt" and result["kind"] == "review_plan":
            print("\nProposed search plan:\n" + json.dumps(result["plan"], indent=2))
            reply = input("Press Enter to approve, or type what to change: ").strip()
            transcript.append({"question": "Approve the search plan?", "answer": reply or "approved"})
            kwargs = {"resume": reply or "approve"}
        else:  # done
            print("\n" + result["markdown"])
            if args.save:
                folder = Path(args.save)
                save_brief(final_state(thread_id), folder)
                (folder / "questions.json").write_text(
                    json.dumps({"request": args.request, "questions_and_answers": transcript}, indent=2),
                    encoding="utf-8",
                )
                print(f"Saved to {folder}/")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
