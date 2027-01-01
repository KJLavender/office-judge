"""The judges built here fit judge-core's contract. The core itself is tested in its own repository."""

import json

import httpx
import pytest

from judge_core import JudgeError, JudgeRequest, Question
from office_judge import backends
from office_judge.backends import LLMJudge, jev, label
from office_judge.demo_backend import demo_judge

REQ = JudgeRequest(state="我的 VPN 密碼是 hunter2", questions=[
    Question(key="leak#0", kind="noul", instructions="Does it leak a secret?"),
    Question(key="team", kind="choice", instructions="Which team?", criteria={"IT": "computers", "HR": "people"}),
    Question(key="urgency", kind="score", instructions="How urgent?", criteria=["low", "mid", "high"]),
])
GOOD = {"q0": {"probability_yes": 0.9}, "q1": {"answer": "IT", "confidence": 0.7}, "q2": {"score": 1.6, "confidence": 0.6}}


def fake_claude(monkeypatch, out, seen=None):
    def run(prompt, system, schema, model="sonnet", timeout=180):
        if seen is not None:
            seen.append((prompt, schema, model))
        return out, 0.003
    monkeypatch.setattr(backends, "claude_json", run)


def test_llm_judge(monkeypatch):
    seen = []
    fake_claude(monkeypatch, GOOD, seen)
    res = LLMJudge("sonnet").judge(REQ)
    [(prompt, schema, model)] = seen  # all questions in one call
    assert schema["required"] == ["q0", "q1", "q2"]  # safe names; the real keys contain '#'
    assert "hunter2" in prompt and "- IT: computers" in prompt and model == "sonnet"
    assert res.model == "llm:sonnet" and res.cost_usd == 0.003
    assert res.answers["leak#0"].value == 0.9
    assert (res.answers["team"].value, res.answers["team"].confidence) == ("IT", 0.7)
    assert (res.answers["urgency"].value, res.answers["urgency"].expected_level) == (2, 1.6)


@pytest.mark.parametrize("out", [{}, GOOD | {"q0": {}}, GOOD | {"q1": {"answer": "Legal", "confidence": 0.9}}])
def test_llm_judge_bad_output_becomes_judge_error(monkeypatch, out):
    fake_claude(monkeypatch, out)
    with pytest.raises(JudgeError):
        LLMJudge().judge(REQ)


def test_jev_uses_this_apps_settings(monkeypatch):
    for name in ("TYPESAFE_BASE_URL", "TYPESAFE_DEFAULT_MODEL", "TYPESAFE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    j = jev()
    assert (j.url, label(j)) == ("https://api.typesafe.ai/v1/systemone", "jev:jev-1.14.0")
    monkeypatch.setenv("TYPESAFE_BASE_URL", "http://127.0.0.1:8195/")
    monkeypatch.setenv("TYPESAFE_DEFAULT_MODEL", "kev-4b")
    j = jev()
    assert (j.url, label(j)) == ("http://127.0.0.1:8195/v1/systemone", "local:kev-4b")

    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"model": "kev-4b", "usage": {"input_tokens": 9}, "answers": {
            "leak#0": {"type": "noul", "noul": 0.97},
            "team": {"type": "choice", "choice": "IT", "confidence": 0.8, "probabilities": {"IT": 0.9, "HR": 0.1}},
            "urgency": {"type": "score", "score": 1.6, "confidence": 0.5, "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}}}})
    monkeypatch.setattr("time.sleep", lambda s: None)
    j.client = httpx.Client(transport=httpx.MockTransport(handler))
    res = j.judge(REQ)  # retried after the 503
    assert len(calls) == 2 and calls[1]["model"] == "kev-4b"
    assert res.model == "kev-4b" and res.cost_usd == 0
    assert res.answers["urgency"].expected_level == 1.6


def test_jev_default_timeout_depends_on_the_server(monkeypatch):
    assert jev(base_url="https://api.typesafe.ai").client.timeout.read == 10
    local = jev(base_url="http://127.0.0.1:8195").client.timeout
    assert (local.read, local.connect) == (120, 5)
    monkeypatch.setenv("TYPESAFE_TIMEOUT", "30")
    assert jev(base_url="http://127.0.0.1:8195").client.timeout.read == 30


def test_labels():
    assert label(LLMJudge("sonnet")) == "llm:sonnet" and label(demo_judge()) == "demo-heuristic"
