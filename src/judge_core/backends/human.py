"""Human review queue backed by SQLite. Answers come back as labels."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

from judge_core.types import JudgeResult, Question, State


def is_valid_answer(q: Question, answer: Any) -> bool:
    if q.kind == "noul":
        return isinstance(answer, bool)
    if q.kind == "choice":
        return answer in q.options
    return isinstance(answer, (int, float)) and not isinstance(answer, bool)


class HumanQueue:
    name = "human"

    def __init__(self, path: str = "human_queue.db"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created REAL, question_id TEXT, state TEXT, question TEXT,
                context TEXT, status TEXT DEFAULT 'pending', answer TEXT, answered REAL, review_key TEXT)"""
        )
        if "review_key" not in {r[1] for r in self.db.execute("PRAGMA table_info(queue)")}:
            self.db.execute("ALTER TABLE queue ADD COLUMN review_key TEXT")  # queue made by an older version
        self.db.execute("CREATE INDEX IF NOT EXISTS queue_review_key ON queue (review_key)")
        self.db.commit()

    def enqueue(self, state: State, qid: str, q: Question, context: dict[str, Any] | None = None,
                review_key: str | None = None) -> int:
        """Add an item. The same review_key is never queued twice while it is still pending."""
        with self._lock:
            if review_key:
                row = self.db.execute(
                    "SELECT id FROM queue WHERE review_key=? AND status='pending'", (review_key,)).fetchone()
                if row:
                    return int(row[0])
            cur = self.db.execute(
                "INSERT INTO queue (created, question_id, state, question, context, review_key) VALUES (?,?,?,?,?,?)",
                (time.time(), qid, json.dumps(state, ensure_ascii=False), q.model_dump_json(),
                 json.dumps(context or {}, ensure_ascii=False), review_key),
            )
            self.db.commit()
        return int(cur.lastrowid)

    def judge_many(self, state: State, questions: dict[str, Question]) -> dict[str, JudgeResult]:
        """Enqueue everything; humans answer asynchronously, so nothing is decided now."""
        for qid, q in questions.items():
            self.enqueue(state, qid, q)
        return {}

    def pending(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT id, question_id, state, question, context FROM queue WHERE status='pending' ORDER BY id"
        ).fetchall()
        return [
            {"id": r[0], "question_id": r[1], "state": json.loads(r[2]),
             "question": json.loads(r[3]), "context": json.loads(r[4])}
            for r in rows
        ]

    def reviewed(self, review_key: str) -> Any:
        """The latest human answer for this key, or None."""
        with self._lock:
            row = self.db.execute(
                "SELECT answer FROM queue WHERE review_key=? AND status='done' ORDER BY answered DESC, id DESC",
                (review_key,)).fetchone()
        return json.loads(row[0]) if row else None

    def resolve(self, item_id: int, answer: Any) -> None:
        """Raises KeyError if the item is not pending, ValueError if the answer does not fit the question."""
        with self._lock:
            row = self.db.execute(
                "SELECT question FROM queue WHERE id=? AND status='pending'", (item_id,)).fetchone()
            if row is None:
                raise KeyError(item_id)
            if not is_valid_answer(Question.model_validate_json(row[0]), answer):
                raise ValueError(f"answer {answer!r} does not fit the question")
            self.db.execute(
                "UPDATE queue SET status='done', answer=?, answered=? WHERE id=?",
                (json.dumps(answer, ensure_ascii=False), time.time(), item_id),
            )
            self.db.commit()

    def labels(self) -> list[dict[str, Any]]:
        """Resolved items, ready to recycle into threshold tuning / classifier training."""
        rows = self.db.execute(
            "SELECT question_id, state, answer FROM queue WHERE status='done' ORDER BY id"
        ).fetchall()
        return [{"question_id": r[0], "state": json.loads(r[1]), "answer": json.loads(r[2])} for r in rows]
