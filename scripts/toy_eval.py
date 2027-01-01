"""Run the DLP sentence judgment over a labelled JSONL file and produce the
threshold sweep, calibration curve, backend comparison and LLM rescue rate.

  uv run python scripts/toy_eval.py                       # demo heuristic, offline
  uv run python scripts/toy_eval.py --backends jev llm    # needs TYPESAFE_API_KEY / claude CLI
  uv run python scripts/toy_eval.py --data data/out/dlp.jsonl --cascade
  # local decision models behind llama-server (/v1/systemone)
  uv run python scripts/toy_eval.py --base-url http://127.0.0.1:8080 --backends local:julia-1 local:laya
  uv run python scripts/toy_eval.py --base-url ... --backends local:julia-1 --cascade --second local:laya

Backend specs: demo | llm | jev | jev:<model id> | local:<model name>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from judge_core import Cascade, Item, load_policies
from judge_core.evaluate import (calibration, compare, plot_reliability, plot_sweep, rescue_rate, run_judge,
                                 sweep_thresholds)
from office_judge.backends import LLMJudge, jev, label
from office_judge.demo_backend import demo_judge

ROOT = Path(__file__).resolve().parent.parent


def make_backend(spec: str, base_url: str | None):
    kind, _, model = spec.partition(":")
    if kind == "demo":
        return demo_judge()
    if kind == "llm":
        return LLMJudge(model) if model else LLMJudge()
    if kind == "jev":
        return jev(model or None)
    if kind == "local":
        if not base_url:
            sys.exit("local:<model> needs --base-url (llama-server address)")
        return jev(model, base_url, timeout=60)
    sys.exit(f"unknown backend {spec}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "toy_dlp.jsonl"))
    ap.add_argument("--backends", nargs="+", default=["demo"])
    ap.add_argument("--base-url", default=None, help="llama-server address for local:<model>")
    ap.add_argument("--cascade", action="store_true", help="also run first backend -> second layer, report rescue rate")
    ap.add_argument("--second", default="llm", help="second layer for --cascade (default llm)")
    ap.add_argument("--out", default=str(ROOT / "data" / "out"))
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    pol = {p.id: p for p in load_policies(ROOT / "src" / "office_judge" / "policies")}["dlp_sensitive"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def q(text):
        return pol.to_question(text=f"{pol.question}\n\n句子：「{text}」")

    backends = {label(b): b for b in (make_backend(spec, args.base_url) for spec in args.backends)}
    golds = {str(i): r["label"] for i, r in enumerate(rows)}
    print(f"{len(rows)} rows from {args.data}\n")
    # one question per row; the row text is the state
    preds = {name: [p for i, r in enumerate(rows)
                    for p in run_judge(be, [{"id": str(i), "state": r["text"]}], q(r["text"]))]
             for name, be in backends.items()}
    print(f"{'backend':28} {'acc':>6} {'n':>4} {'err':>4} {'p50ms':>8} {'p95ms':>8} {'$/1k':>8}")
    for name, t in compare(preds, golds)["backends"].items():
        print(f"{name:28} {t['accuracy']:6.3f} {t['n'] - t['failures']:4d} {t['failures']:4d} "
              f"{t['latency_p50_ms']:8.0f} {t['latency_p95_ms']:8.0f} {t['cost_per_1k_usd']:8.4f}")

    for name, ps in preds.items():
        if failed := sum(p.answer is None for p in ps):
            print(f"\n[{name}] skipped plots: {failed} rows failed")
            continue
        sweep, cal = sweep_thresholds(ps, golds, [0.5 + i / 40 for i in range(21)]), calibration(ps, golds)
        safe = name.replace(":", "_")
        plot_sweep({name: sweep}, str(out_dir / f"sweep_{safe}.png"), f"Threshold sweep, {pol.id}")
        plot_reliability({name: cal}, str(out_dir / f"calibration_{safe}.png"), f"Calibration, {pol.id}")
        low = pol.thresholds.no_if_below
        missed = sum(p.answer.value < low and golds[p.id] for p in ps)
        print(f"\n[{name}] ECE={cal['ece']:.3f}  plots: {out_dir}")
        print(f"  leaks auto-passed at no_if_below={low}: {missed}")
        for r in sweep[::5]:
            t = r["threshold"]
            print(f"  gray zone [{1 - t:.2f}, {t:.2f}]  auto {r['coverage']:5.1%}  error {r['error_rate']:5.1%}")

    if args.cascade:
        second = make_backend(args.second, args.base_url)
        two = pol.model_copy(update={"fallback": ["llm"]})
        cascade = Cascade([two], {"jev": next(iter(backends.values())), "llm": second})
        decisions = [cascade.run_items(r["text"], {str(i): Item(two, q(r["text"]))})[str(i)] for i, r in enumerate(rows)]
        rr = rescue_rate(decisions, golds)
        print(f"\n{label(second)} rescue rate over {rr['n']} gray items: rescued {rr['rescued']:.1%}, "
              f"broke {rr['broke']:.1%}, agreed {rr['agreed']:.1%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
