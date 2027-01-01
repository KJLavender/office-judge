"""The judges this app puts into judge-core's cascade, set up from its own environment variables.

The LLM judge keeps its own prompt instead of judge-core's: the "llm:" thresholds in policies/dlp.yaml were
tuned on exactly this wording and do not carry over to another one.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from judge_core import Answer, JevJudge, JudgeError, JudgeRequest, JudgeResult, Question
from judge_core.judges.fake import spread
from judge_core.judges.llm import claude_cli_runner

DEFAULT_MODEL = os.environ.get("JUDGE_LLM_MODEL", "sonnet")
TYPESAFE = "https://api.typesafe.ai"


def jev(model: str | None = None, base_url: str | None = None, timeout: float | None = None) -> JevJudge:
    """TypeSafe's Jev, or any server that speaks the same format (jev-rs, llama.cpp).

    timeout: seconds; default TYPESAFE_TIMEOUT, else 10 on TypeSafe and 120 elsewhere, because a local model
    on CPU needs about 1 s per question."""
    base = (base_url or os.environ.get("TYPESAFE_BASE_URL") or TYPESAFE).rstrip("/")
    if timeout is None:
        timeout = float(os.environ.get("TYPESAFE_TIMEOUT") or (10 if base == TYPESAFE else 120))
    return JevJudge(model=model or os.environ.get("TYPESAFE_DEFAULT_MODEL", "jev-1.14.0"),
                    url=f"{base}/v1/systemone", max_retries=4,
                    timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)))  # type: ignore[arg-type]


def label(judge: Any) -> str:
    """Name shown in the web page and in reports."""
    if isinstance(judge, JevJudge):
        return f"{'local' if judge.is_local else 'jev'}:{judge.model}"
    return f"llm:{judge.model}" if isinstance(judge, LLMJudge) else judge.name


def claude_json(prompt: str, system: str, schema: dict[str, Any], model: str = DEFAULT_MODEL,
                timeout: int = 180) -> tuple[dict[str, Any], float]:
    """Run `claude -p` with a JSON schema; return (structured output, cost in USD)."""
    out = claude_cli_runner(model=model, effort="medium", timeout=timeout)(system, prompt, schema)
    return out["structured_output"], float(out.get("total_cost_usd") or 0.0)


SYSTEM = (
    "You are a careful classifier. Answer every question strictly from the given state. "
    "Report honest probabilities: use values near 0.5 when the state is ambiguous."
)


def _answer_schema(q: Question) -> dict[str, Any]:
    if q.kind == "noul":
        return {
            "type": "object",
            "properties": {"probability_yes": {"type": "number", "minimum": 0, "maximum": 1}},
            "required": ["probability_yes"],
        }
    if q.kind == "choice":
        return {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "enum": q.options},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["answer", "confidence"],
        }
    return {
        "type": "object",
        "properties": {
            "score": {"type": "number", "minimum": 0, "maximum": len(q.options) - 1},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["score", "confidence"],
    }


def _describe(name: str, q: Question) -> str:
    lines = [f"### {name} ({q.kind})", q.instructions]
    if q.kind == "choice":
        lines += [f"- {k}: {v}" for k, v in q.criteria.items()]  # type: ignore[union-attr]
    elif q.kind == "score":
        lines += [f"- level {i}: {v}" for i, v in enumerate(q.criteria)]  # type: ignore[arg-type]
    elif q.criteria:
        lines += [f"- yes means: {q.criteria.get('true', '')}", f"- no means: {q.criteria.get('false', '')}"]  # type: ignore[union-attr]
    return "\n".join(lines)


def _parse(q: Question, a: dict[str, Any]) -> Answer:
    if q.kind == "noul":
        return Answer.noul(a["probability_yes"])
    return spread(q, a["answer"] if q.kind == "choice" else a["score"], float(a["confidence"]))


class LLMJudge:
    name = "llm"

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def judge(self, req: JudgeRequest) -> JudgeResult:
        # schema property names must match ^[a-zA-Z0-9_.-]{1,64}$ and real keys contain '#', so number them
        named = [(f"q{i}", q) for i, q in enumerate(req.questions)]
        state = req.state if isinstance(req.state, str) else json.dumps(req.state, ensure_ascii=False, indent=1)
        prompt = "## State\n" + state + "\n\n## Questions\n" + "\n\n".join(_describe(n, q) for n, q in named)
        schema = {"type": "object", "properties": {n: _answer_schema(q) for n, q in named},
                  "required": [n for n, _ in named]}
        t0 = time.perf_counter()
        out, cost = claude_json(prompt, SYSTEM, schema, model=self.model)
        latency = (time.perf_counter() - t0) * 1000
        try:
            answers = {q.key: _parse(q, out[n]) for n, q in named}
        except (KeyError, TypeError, ValueError) as e:
            raise JudgeError(f"llm output missing/invalid answer: {e}") from e
        return JudgeResult(judge=self.name, answers=answers, latency_ms=latency, cost_usd=cost,
                           model=f"llm:{self.model}", raw=out)
