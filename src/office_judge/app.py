"""Web API + demo page.  Run: uv run uvicorn office_judge.app:app --reload

Backends are picked from the environment:
  OFFICE_JUDGE_PRIMARY   jev | llm | demo   (default: jev if TYPESAFE_API_KEY/TYPESAFE_BASE_URL is set, else demo)
  OFFICE_JUDGE_FALLBACK  on | off           LLM as second layer (default: on when the claude CLI exists)
  OFFICE_JUDGE_WRITER    on | off           LLM writes block reasons and resolves deadlines (same default)
  TYPESAFE_BASE_URL      point at a jev-rs server to use a local decision model
  OFFICE_JUDGE_DATA_DIR  where the audit log and the review queue are stored (default: data/out)
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from judge_core import Question, Store

from office_judge.backends import LLMJudge, jev, label
from office_judge.demo_backend import demo_judge
from office_judge.pipelines import OfficeJudge
from office_judge.text import Vault
from office_judge.writer import ClaudeWriter

HERE = Path(__file__).parent


def _flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.lower() in ("1", "on", "true", "yes")


def build_from_env(data_dir: str | Path | None = None) -> OfficeJudge:
    data_dir = data_dir or os.environ.get("OFFICE_JUDGE_DATA_DIR", "data/out")
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    has_jev = bool(os.environ.get("TYPESAFE_API_KEY") or os.environ.get("TYPESAFE_BASE_URL"))
    kind = os.environ.get("OFFICE_JUDGE_PRIMARY", "jev" if has_jev else "demo")
    has_claude = shutil.which("claude") is not None
    primary = {"jev": jev, "llm": LLMJudge, "demo": demo_judge}[kind]()
    llm = LLMJudge() if _flag("OFFICE_JUDGE_FALLBACK", has_claude) and kind != "llm" else None
    writer = ClaudeWriter() if _flag("OFFICE_JUDGE_WRITER", has_claude) else None
    return OfficeJudge(
        primary=primary,
        llm=llm,
        writer=writer,
        store=Store(Path(data_dir) / "decisions.db"),  # audit log and review queue
    )


app = FastAPI(title="office-judge")
oj = build_from_env()


class TextIn(BaseModel):
    text: str
    attendees: list[str] | None = None
    explain: bool = True  # /api/dlp only: False skips the LLM-written reason, which takes seconds


class UnmaskIn(BaseModel):
    text: str
    mapping: dict[str, str]


class AnswerIn(BaseModel):
    answer: Any


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/config")
def config() -> dict[str, Any]:
    judges = oj.cascade.judges
    return {
        "primary": label(judges["jev"]),
        "llm": label(judges["llm"]) if "llm" in judges else None,
        "writer": type(oj.writer).__name__ if oj.writer else None,
        "attendees": oj.company.get("default_attendees", []),
        "company": oj.company.get("name"),
    }


@app.post("/api/analyze")
def analyze(body: TextIn) -> dict[str, Any]:
    return oj.analyze(body.text, body.attendees)


@app.post("/api/dlp")
def dlp(body: TextIn) -> dict[str, Any]:
    return oj.dlp(body.text, explain=body.explain).model_dump()


@app.post("/api/ticket")
def ticket(body: TextIn) -> dict[str, Any]:
    return oj.route_ticket(body.text).model_dump()


@app.post("/api/actions")
def actions(body: TextIn) -> dict[str, Any]:
    return oj.extract_actions(body.text, body.attendees).model_dump()


@app.post("/api/unmask")
def unmask(body: UnmaskIn) -> dict[str, str]:
    """Restore placeholders in, e.g., an external AI's reply to masked text."""
    return {"text": Vault(mapping=dict(body.mapping)).unmask(body.text)}


@app.get("/api/queue")
def queue() -> list[dict[str, Any]]:
    return [{"id": r["id"], "question_id": r["policy_id"], "state": json.loads(r["state"]),
             "question": json.loads(r["question"]), "context": json.loads(r["context"])}
            for r in oj.cascade.store.pending()]


@app.post("/api/queue/{item_id}")
def answer(item_id: int, body: AnswerIn) -> dict[str, str]:
    """Record a reviewer's answer. The same sentence or ticket, sent again, uses it."""
    store = oj.cascade.store
    with store.lock:  # two reviewers may answer at the same time
        item = store.queue_item(item_id)
        if item is None or item["status"] != "pending":
            raise HTTPException(404, f"no pending item {item_id}")
        q = Question.model_validate_json(item["question"])
        if not (isinstance(body.answer, bool) if q.kind == "noul" else body.answer in q.options):
            raise HTTPException(422, f"answer {body.answer!r} does not fit the question")
        store.label(item_id, body.answer)
    return {"status": "ok"}
