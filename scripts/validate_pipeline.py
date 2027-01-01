"""End-to-end DLP check: every row goes through OfficeJudge.dlp() exactly as the app would run it.

  TYPESAFE_BASE_URL=http://127.0.0.1:8195 TYPESAFE_DEFAULT_MODEL=kev-4b \
      uv run python scripts/validate_pipeline.py --data data/out/dlp_val.jsonl

A row counts as flagged when the action is mask or block. Block reasons are not generated
(writer off) to keep the run fast; decisions are unaffected. Use --workers 1 when you want to
report latency: messages checked at the same time slow each other down.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "out" / "dlp_val.jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.environ.setdefault("OFFICE_JUDGE_WRITER", "off")
    from office_judge.app import build_from_env
    from office_judge.backends import label

    oj = build_from_env(ROOT / "data" / "out" / "pipeline_eval")
    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    judges, store = oj.cascade.judges, oj.cascade.store
    print(f"primary {label(judges['jev'])}, fallback {label(judges['llm']) if 'llm' in judges else None}, {len(rows)} rows")

    before = len(store.decisions("dlp_sensitive"))

    def check(r):
        t0 = time.perf_counter()
        res = oj.dlp(r["text"], explain=False)
        return res, time.perf_counter() - t0

    with ThreadPoolExecutor(args.workers) as ex:
        out = list(ex.map(check, rows))
    flagged = [res.action != "pass" for res, _ in out]
    lat = [t for _, t in out]
    errors = [(r["label"], res.action, r["text"][:70]) for r, (res, _) in zip(rows, out)
              if (res.action != "pass") != r["label"]]
    by_rule = sum(bool(res.rule_hits) and not r["label"] for r, (res, _) in zip(rows, out))
    rule_leaks = sum(bool(res.rule_hits) and r["label"] for r, (res, _) in zip(rows, out))

    decisions = store.decisions("dlp_sensitive")[before:]
    sentences = len(decisions)
    to_llm = sum("llm" in d["path"] for d in decisions)
    to_human = sum(d["decided_by"] == "queued" for d in decisions)

    y = [r["label"] for r in rows]
    pos, neg = sum(y), len(y) - sum(y)
    miss = sum((not f) and t for f, t in zip(flagged, y))
    fb = sum(f and not t for f, t in zip(flagged, y))
    lat.sort()
    print(f"acc {1 - (miss + fb) / len(y):.2f}  miss {miss}/{pos}  false flag {fb}/{neg} ({by_rule} of them by rules)")
    print(f"rules alone catch {rule_leaks}/{pos} leaks")
    print(f"sentences {sentences}: to LLM {to_llm} ({to_llm / max(sentences, 1):.0%}), to human {to_human}")
    print(f"latency per message p50 {lat[len(lat) // 2]:.2f}s  p95 {lat[int(len(lat) * 0.95)]:.2f}s  ({args.workers} at a time)")
    print("\nerrors (label, action, text):")
    for e in errors:
        print(f"  {'LEAK' if e[0] else 'ok  '} {e[1]:5} {e[2]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
