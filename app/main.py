"""FastAPI server: the web UI and one streaming endpoint.

POST /api/run   body: {"request": "...", "user_id": "...", "review_plan": bool}   -> start
                body: {"thread_id": "...", "resume": <answers | plan reply>}        -> resume
Responds with newline-delimited JSON events (see runner.stream_run).

Run:  uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import ROOT
from app.runner import GRAPH, stream_run

app = FastAPI(title="Talent Market Scout")


class RunBody(BaseModel):
    request: str | None = Field(default=None, max_length=300)
    user_id: str = Field(default="demo", max_length=64)
    review_plan: bool = False
    thread_id: str | None = None
    resume: Any = None


@app.post("/api/run")
def run(body: RunBody):
    if body.resume is None and not (body.request or "").strip():
        raise HTTPException(400, "Type a hiring request, e.g. 'Data Analyst, Bangalore'.")
    if body.resume is not None and not body.thread_id:
        raise HTTPException(400, "thread_id is required to resume a run.")
    events = stream_run(
        thread_id=body.thread_id,
        request=(body.request or "").strip(),
        user_id=body.user_id,
        review_plan=body.review_plan,
        resume=body.resume,
    )
    return StreamingResponse((json.dumps(e) + "\n" for e in events), media_type="application/x-ndjson")


@app.get("/api/graph")
def graph_diagram():
    """The compiled graph as Mermaid, for the UI's 'How it works' panel."""
    return {"mermaid": GRAPH.get_graph().draw_mermaid()}


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
