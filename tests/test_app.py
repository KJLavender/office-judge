"""The web API, with the keyword heuristic as judge."""

import pytest
from fastapi.testclient import TestClient

from judge_core.backends import FakeJudge, HumanQueue
from office_judge import app as app_mod
from office_judge.demo_backend import demo_judge
from office_judge.pipelines import OfficeJudge

GRAY = "這是內部的系統說明。"  # the heuristic is unsure about this one


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "oj", OfficeJudge(primary=demo_judge(), human=HumanQueue(str(tmp_path / "q.db"))))
    return TestClient(app_mod.app)


def test_page_and_config(client):
    assert "待人工審核" in client.get("/").text
    assert client.get("/api/config").json()["primary"] == "demo-heuristic"


def test_dlp_then_unmask_restores_the_original(client):
    r = client.post("/api/dlp", json={"text": "手機 0912-345-678", "explain": False}).json()
    assert r["action"] == "mask" and "0912" not in r["masked_text"]
    back = client.post("/api/unmask", json={"text": r["masked_text"], "mapping": r["mapping"]}).json()
    assert back["text"] == "手機 0912-345-678"


def test_analyze_ticket_and_actions(client):
    assert set(client.post("/api/analyze", json={"text": "VPN 連不上"}).json()) == {"dlp", "ticket", "actions"}
    assert client.post("/api/ticket", json={"text": "VPN 連不上，電腦也不能用"}).json()["team"] == "IT"
    r = client.post("/api/actions", json={"text": "這個請小明處理。", "attendees": ["小明"]}).json()
    assert r["items"][0]["owner"] == "小明" and r["unprocessed"] == 0


@pytest.mark.parametrize("answer,action", [(False, "pass"), (True, "mask")])
def test_review_decides_the_same_sentence_next_time(client, answer, action):
    assert client.post("/api/dlp", json={"text": GRAY}).json()["action"] == "block"
    client.post("/api/dlp", json={"text": GRAY})  # sending it again does not queue it twice
    [item] = client.get("/api/queue").json()
    assert item["context"]["sentence"] == GRAY
    assert client.post(f"/api/queue/{item['id']}", json={"answer": answer}).status_code == 200
    assert client.get("/api/queue").json() == []
    assert client.post("/api/dlp", json={"text": GRAY}).json()["action"] == action
    assert client.post("/api/dlp", json={"text": "這是內部的另一份說明。"}).json()["action"] == "block"


def test_review_of_a_ticket(client):
    text = "你好，我的東西壞了沒辦法用"
    assert client.post("/api/ticket", json={"text": text}).json()["team"] is None
    [item] = client.get("/api/queue").json()
    assert client.post(f"/api/queue/{item['id']}", json={"answer": "Marketing"}).status_code == 422
    assert client.post(f"/api/queue/{item['id']}", json={"answer": "Facilities"}).status_code == 200
    assert client.post("/api/ticket", json={"text": text}).json()["team"] == "Facilities"


def test_review_rejects_bad_answers(client):
    client.post("/api/dlp", json={"text": GRAY})
    [item] = client.get("/api/queue").json()
    assert client.post(f"/api/queue/{item['id']}", json={"answer": "yes"}).status_code == 422
    assert client.post("/api/queue/9999", json={"answer": True}).status_code == 404
    assert len(client.get("/api/queue").json()) == 1  # still waiting


def test_judge_outage_is_visible(client, monkeypatch):
    down = FakeJudge(lambda *a: None, fail=True)
    monkeypatch.setattr(app_mod, "oj", OfficeJudge(primary=down))
    r = client.post("/api/analyze", json={"text": "請 Kevin 明天交報告。"}).json()
    assert r["dlp"]["action"] == "block"
    assert r["actions"]["items"] == [] and r["actions"]["unprocessed"] == 1
