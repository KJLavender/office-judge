import datetime as dt

import pytest

from judge_core import FakeJudge, Store
from office_judge.demo_backend import demo_judge
from office_judge.detectors import Scanner, build_scanner, lexicon_detector, valid_tw_id, valid_ubn
from office_judge.pipelines import OfficeJudge
from office_judge.text import Vault, split_sentences

RULE = build_scanner(["北極星"], ["宏遠銀行"])


def kinds(text):
    return [f.detector for f in RULE.scan(text)]


@pytest.mark.parametrize("text,expected", [
    ("身分證 A123456789", ["tw_id"]),
    ("身分證 A123456788", []),  # bad checksum
    ("居留證 A800000014", ["tw_arc"]),
    ("統編 22099131", ["tw_ubn"]),
    ("訂單編號 22099131", []),  # 8 digits without context
    ("手機 0912-345-678", ["tw_mobile"]),
    ("卡號 4111 1111 1111 1111", ["credit_card"]),
    ("卡號 4111 1111 1111 1112", []),
    ("key AKIAABCDEFGHIJKLMNOP", ["aws_key"]),
    ("token ghp_" + "a" * 36, ["github_token"]),
    ("api_key=sk-proj-abcdefghijklmnopqrstuvwx", ["api_key"]),
    ("密碼是 Hunter2024!", ["password"]),
    ("密碼是Hunter2024!請收好", ["password"]),
    ("密碼：Hunter2024！", ["password"]),
    ("請問我的密碼是不是又過期了？", []),  # a question about a password, not a password
    ("密碼：請洽資訊部同仁領取", []),
    ("手機 0912-345-678 4111 1111 1111 1111", ["tw_mobile", "credit_card"]),
    ("卡號 4111 1111 1111 1111 123", ["credit_card"]),  # card followed by its CVV
    ("Amex 3782 822463 10005", ["credit_card"]),
    ("手機 ０９１２３４５６７８", ["tw_mobile"]),  # full-width digits
    ("身分證 Ａ１２３４５６７８９", ["tw_id"]),
    ("北極星要延期", ["codename"]),
    ("客戶是宏遠銀行", ["customer"]),
])
def test_detectors(text, expected):
    assert kinds(text) == expected


def test_overlapping_findings_are_joined():
    scanner = Scanner([lexicon_detector("a", "codename", ["Polaris X"]), lexicon_detector("b", "customer", ["X Corp"])])
    [f] = scanner.scan("the Polaris X Corp deal")
    assert f.text == "Polaris X Corp"


def test_checksums():
    assert valid_tw_id("A123456789") and not valid_tw_id("A123456780")
    assert valid_ubn("04595257") and not valid_ubn("12345678")


def test_split_sentences_mixed_language():
    s = split_sentences("第一句。Second one. Third!\n第四句？")
    assert [x.text for x in s] == ["第一句。", "Second one.", "Third!", "第四句？"]
    text = "甲。乙！"
    assert all(text[x.start:x.end] == x.text for x in split_sentences(text))


def test_vault_roundtrip_and_stable_placeholders():
    text = "A123456789 和 A123456789 以及 B123456780"
    v = Vault()
    findings = RULE.scan(text)
    masked = v.mask_findings(text, findings)
    assert "A123456789" not in masked
    assert masked.count("[身分證號_1]") == 2
    assert v.unmask(masked) == text
    # external AI reply that reuses the placeholders
    assert v.unmask("已處理 [身分證號_1]") == "已處理 A123456789"


class FakeWriter:
    def explain(self, text, finding):
        return "這句提到未公開的營收數字"

    def resolve_actions(self, items, today):
        return [{"i": it["i"], "task": "寄出報價單", "due_date": "2026-11-04", "due_text": "下週三前"} for it in items]


@pytest.fixture
def oj(tmp_path):
    return OfficeJudge(primary=demo_judge(), writer=FakeWriter(), store=Store(tmp_path / "decisions.db"))


def test_dlp_pass(oj):
    r = oj.dlp("明天下午三點開會，記得帶筆電。")
    assert r.action == "pass" and r.masked_text == "明天下午三點開會，記得帶筆電。"


def test_dlp_masks_pii_and_semantic(oj):
    r = oj.dlp("聯絡人手機 0912-345-678。下一季營收預估 3 億。謝謝。")
    assert r.action == "mask"
    assert "0912" not in r.masked_text and "3 億" not in r.masked_text
    assert "[機密內容_1]" in r.masked_text and "謝謝" in r.masked_text
    assert any("營收" in x for x in r.reasons)  # writer reason used
    assert Vault(mapping=r.mapping).unmask(r.masked_text).startswith("聯絡人手機 0912-345-678")


def test_dlp_blocks_secrets(oj):
    r = oj.dlp("測試環境 api_key=sk-proj-abcdefghijklmnopqrstuvwx 先給你")
    assert r.action == "block" and any("更換" in x for x in r.reasons)


def test_dlp_gray_sentence_blocks_pending_review(oj):
    r = oj.dlp("這是內部的系統說明。")  # demo judge: gray, no LLM -> human queue
    assert r.action == "block"
    assert r.flagged[0].status == "queued"
    [item] = oj.cascade.store.pending()
    # once a person says it is fine, the same message goes through
    oj.cascade.store.label(item["id"], False)
    assert oj.dlp("這是內部的系統說明。").action == "pass"


def test_review_applies_to_the_sentence_in_any_message():
    answers = iter([0.3, 0.99, 0.01])  # later the model is sure, but a person already decided
    judge = FakeJudge(lambda state, q: next(answers))
    oj = OfficeJudge(primary=judge, store=Store())
    assert oj.dlp("這是內部的系統說明。").action == "block"
    oj.cascade.store.label(oj.cascade.store.pending()[0]["id"], False)
    r = oj.dlp("下一季營收預估 3 億。這是內部的系統說明。謝謝。")
    assert [f.index for f in r.flagged] == [0]
    assert len(judge.requests[-1].questions) == 2  # the reviewed sentence is not asked again


def test_dlp_gray_without_a_review_queue_never_passes():
    r = OfficeJudge(primary=demo_judge()).dlp("這是內部的系統說明。")
    assert r.action == "block" and r.flagged[0].status == "fallback"


def test_dlp_llm_settles_gray_sentences_in_one_call():
    llm = FakeJudge(lambda state, q: 0.02, name="llm:fake")
    r = OfficeJudge(primary=demo_judge(), llm=llm).dlp("這是內部的系統說明。\n那是內部的流程說明。\n謝謝大家。")
    assert r.action == "pass"
    assert len(llm.requests) == 1 and len(llm.requests[0].questions) == 2


@pytest.mark.parametrize("model,action", [("kev-4b", "pass"), ("jev-1.14.0", "block")])
def test_dlp_thresholds_depend_on_the_model(model, action):
    primary = FakeJudge(lambda state, q: 0.1, name=model)  # kev-4b may say no up to 0.15, others up to 0.05
    assert OfficeJudge(primary=primary).dlp("一般內容。").action == action

def test_dlp_never_sends_known_pii_to_judge(tmp_path):
    seen = []
    spy = FakeJudge(lambda s, q: (seen.append((s, q.instructions)), 0.01)[1])
    OfficeJudge(primary=spy).dlp("身分證 A123456789，北極星下週上線。")
    assert seen and all("A123456789" not in s and "北極星" not in s and "北極星" not in ins for s, ins in seen)


def test_no_job_sends_known_values_to_the_judge():
    seen = []

    def spy(state, q):
        seen.append(f"{state} {q.instructions}")
        return 0.9 if q.kind == "noul" else (q.options[0], 0.9)

    oj = OfficeJudge(primary=FakeJudge(spy))
    r = oj.analyze("北極星要延期，宏遠銀行那邊請 Kevin 打 0912-345-678 通知。")
    assert len(seen) >= 6
    assert not any(v in s for s in seen for v in ("北極星", "宏遠銀行", "0912"))
    assert "北極星" in r["actions"]["items"][0]["sentence"]  # the user still sees the real text


def test_dlp_checks_quoted_reply_lines(oj):
    r = oj.dlp("收到，謝謝。\n> 身分證 A123456789\n>> 下一季營收預估 3 億")
    assert r.action == "mask" and r.sentences_checked == 3
    assert "A123456789" not in r.masked_text and "3 億" not in r.masked_text


def test_zero_width_characters_do_not_hide_an_id(oj):
    assert oj.dlp("身分證 A1234\u200b56789").action == "mask"


def test_mask_keeps_full_width_original():
    text = "手機 ０９１２３４５６７８"
    v = Vault()
    assert v.unmask(v.mask_findings(text, RULE.scan(text))) == text


def test_dlp_fails_closed(tmp_path):
    down = FakeJudge(lambda *a: None, fail=True)
    r = OfficeJudge(primary=down).dlp("一般內容。")
    assert r.action == "block" and r.flagged[0].status == "fallback"


def test_ticket_routing(oj):
    r = oj.route_ticket("整個業務部 VPN 連不上，outlook 也收不到信")
    assert r.team == "IT" and r.urgency == 3.0 and r.urgency_label == "非常緊急"


def test_ticket_unclear_goes_to_human(oj):
    r = oj.route_ticket("你好，我的東西壞了沒辦法用")
    assert r.team is None and r.trace["team"]["status"] == "queued"
    [item] = oj.cascade.store.pending("ticket_team")
    oj.cascade.store.label(item["id"], "Facilities")
    r = oj.route_ticket("你好，我的東西壞了沒辦法用")
    assert r.team == "Facilities" and r.trace["team"]["decided_by"] == "human"


def test_actions(oj):
    text = "Kevin：客訴處理完了。\n怡君：報價單下週三前要寄出，這個請志明處理。\nAmy：我來整理教材。\n大家辛苦了。"
    r = oj.extract_actions(text, ["Kevin", "怡君", "志明", "Amy"], today=dt.date(2026, 10, 29))
    sentences = [a.sentence for a in r.items]
    assert len(r.items) == 2 and r.postprocessed
    assert "志明" in sentences[0] and r.items[0].owner == "志明"
    assert r.items[0].due_date == "2026-11-04"
    # one primary call for all sentences and all questions
    assert len(oj.cascade.judges["jev"].requests) == 1


def test_analyze_runs_all_three(oj):
    out = oj.analyze("請建宏幫忙申請 VPN 帳號，身分證 A123456789。")
    assert set(out) == {"dlp", "ticket", "actions"}
    assert out["dlp"]["action"] == "mask"
    assert out["ticket"]["team"] == "IT"
    assert out["actions"]["items"]


def test_non_ticket_skips_routing_and_queue(oj):
    r = oj.route_ticket("今天天氣很好，大家中午一起吃飯吧。")
    assert r.is_ticket is False and r.team is None
    assert oj.cascade.store.pending() == []
