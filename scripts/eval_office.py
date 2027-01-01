"""Accuracy of the ticket and action-item jobs, run through the same code as the app.

  TYPESAFE_BASE_URL=http://127.0.0.1:8195 TYPESAFE_DEFAULT_MODEL=kev-4b uv run python scripts/eval_office.py ticket
  uv run python scripts/eval_office.py actions          # no model configured: the keyword heuristic, as a baseline

The main judge is chosen by the same environment variables as the app. The LLM second layer, the
writer and the human queue are off, so the numbers describe the main judge alone.
Deadlines are not scored: the data holds the original wording of a deadline, not a date.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from bench_dlp import auc  # noqa: E402

from judge_core import Answer  # noqa: E402
from office_judge.backends import label  # noqa: E402
from office_judge.pipelines import UNASSIGNED, OfficeJudge  # noqa: E402
from office_judge.text import Vault, clean, split_sentences  # noqa: E402


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def share(hits, total):
    return f"{hits}/{total} ({hits / total:.0%})" if total else "0/0"


latest = threading.local()  # each thread's latest decisions


def keep_decisions(cascade):
    run = cascade.run_items

    def run_items(state, items):
        latest.decisions = run(state, items)
        return latest.decisions

    cascade.run_items = run_items


def first(decision) -> Answer:
    """The main judge's own answer, before thresholds."""
    tier = decision.tiers[0]
    if "error" in tier:
        raise RuntimeError(f"judge failed: {tier['error']}")
    return Answer.model_validate(tier["answer"])


def meeting_text(meeting):
    return "\n".join(s["text"].replace("\n", " ") for s in meeting["sentences"])


def eval_ticket(oj, tickets, meetings, pool):
    def run(text):
        oj.route_ticket(text)
        return latest.decisions

    out = list(pool.map(run, [t["text"] for t in tickets]))
    non = list(pool.map(run, [meeting_text(m) for m in meetings]))
    n = len(tickets)
    seen = sum(first(d["is_request"]).value >= 0.5 for d in out)
    wrong = sum(first(d["is_request"]).value >= 0.5 for d in non)
    print(f"recognised as a ticket: {share(seen, n)};  meeting notes mistaken for a ticket: {share(wrong, len(non))}")

    right = [first(d["team"]).value == t["team"] for d, t in zip(out, tickets)]
    auto = [d["team"].status == "decided" for d in out]
    print(f"team, always taking the top answer: {share(sum(right), n)}")
    print(f"team, assigned automatically: {sum(auto)}/{n}, of which correct {share(sum(r for r, a in zip(right, auto) if a), sum(auto))}")
    for team in ("IT", "HR", "Finance", "Facilities"):
        rows = [r for r, t in zip(right, tickets) if t["team"] == team]
        print(f"    {team:11} {share(sum(rows), len(rows))}")

    urg = [first(d["urgency"]).expected_level for d in out]
    gold = [t["urgency"] for t in tickets]
    print(f"urgency, same level: {share(sum(round(u) == g for u, g in zip(urg, gold)), n)};  "
          f"at most one level off: {share(sum(abs(round(u) - g) <= 1 for u, g in zip(urg, gold)), n)};  "
          f"AUC urgent (2-3) above not urgent (0-1): {auc(urg, [g >= 2 for g in gold]):.2f}")


def eval_actions(oj, meetings, pool):
    def run(m):
        text = meeting_text(m)
        oj.extract_actions(text)
        d = latest.decisions
        masked = Vault().mask_findings(clean(text), oj.scanner.scan(clean(text)))
        lines = [(0.0, None)] * len(m["sentences"])  # a labelled line may be split into several sentences
        for i, s in enumerate(split_sentences(masked)):
            k = masked.count("\n", 0, s.start)
            p = first(d[f"act#{i}"]).value
            if p >= lines[k][0]:
                lines[k] = (p, d[f"own#{i}"].decision)
        return lines

    got = [x for lines in pool.map(run, meetings) for x in lines]
    gold = [s for m in meetings for s in m["sentences"]]
    y = [s["is_action"] for s in gold]
    probs = [p for p, _ in got]
    print(f"{len(gold)} lines, {sum(y)} action items;  AUC {auc(probs, y):.2f}")
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        flagged = [p >= t for p in probs]
        tp = sum(f and g for f, g in zip(flagged, y))
        note = "   <- the app" if t == oj.policies["is_action_item"].thresholds.yes_if_above else ""
        print(f"    threshold {t}: found {share(tp, sum(y))}, correct among flagged {share(tp, sum(flagged))}{note}")
    cut = oj.policies["is_action_item"].thresholds.yes_if_above
    pairs = [(o if o != UNASSIGNED else None, g["owner"]) for (p, o), g in zip(got, gold) if g["is_action"] and p >= cut]
    named = [(o, g) for o, g in pairs if g]
    print(f"owner, among items found: {share(sum(o == g for o, g in pairs), len(pairs))};  "
          f"when someone is named: {share(sum(o == g for o, g in named), len(named))};  "
          f"given to the wrong person: {sum(o is not None and o != g for o, g in pairs)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["ticket", "actions"])
    ap.add_argument("--tickets", default=str(ROOT / "data" / "out" / "ticket_100.jsonl"))
    ap.add_argument("--meetings", default=str(ROOT / "data" / "out" / "action_20.jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.environ["OFFICE_JUDGE_DATA_DIR"] = tempfile.mkdtemp()  # keep the app's own audit log and queue out of this
    from office_judge.app import oj as app_judge

    main_judge = app_judge.cascade.judges["jev"]
    oj = OfficeJudge(primary=main_judge)
    keep_decisions(oj.cascade)
    print(f"== {args.job}, main judge {label(main_judge)}")
    with ThreadPoolExecutor(args.workers) as pool:
        if args.job == "ticket":
            eval_ticket(oj, load(args.tickets), load(args.meetings), pool)
        else:
            eval_actions(oj, load(args.meetings), pool)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
