"""Compare your labels in human_labels.csv with the LLM-written labels and with the models' answers.

  uv run python scripts/score_human.py

Fill in the your_label column with 1 (confidential) or 0 (fine to send). Empty rows are skipped,
so you can run this before the sheet is finished.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = {"dev": "dlp_100", "val": "dlp_val"}


def read_sheet(path: Path) -> list[dict]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp950")  # Excel on a Traditional Chinese Windows may save as Big5
    return list(csv.DictReader(io.StringIO(text)))


def agreement(a: list[bool], b: list[bool]) -> tuple[int, float]:
    """(number equal, Cohen's kappa). Kappa removes the agreement two people reach by chance."""
    n = len(a)
    same = sum(x == y for x, y in zip(a, b))
    chance = (sum(a) * sum(b) + (n - sum(a)) * (n - sum(b))) / n**2
    return same, 1.0 if chance == 1 else (same / n - chance) / (1 - chance)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(ROOT / "data" / "out" / "human_labels.csv"))
    args = ap.parse_args()
    out = ROOT / "data" / "out"
    data = {s: [json.loads(x) for x in (out / f"{f}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            for s, f in SETS.items()}

    sheet = read_sheet(Path(args.sheet))
    column = next(c for c in sheet[0] if c.startswith("your_label"))
    done = []
    for r in sheet:
        label = (r[column] or "").strip()
        if not label:
            continue
        if label not in ("0", "1"):
            sys.exit(f"row {r['set']}/{r['row']}: label must be 0 or 1, got {label!r}")
        done.append((r["set"], int(r["row"]), label == "1"))
    print(f"{len(done)} of {len(sheet)} rows labelled")
    if not done:
        return

    human = [y for _, _, y in done]
    llm_labels = [data[s][i]["label"] for s, i, _ in done]
    same, kappa = agreement(human, llm_labels)
    print(f"LLM-written labels agree with you on {same}/{len(done)} (kappa {kappa:.2f})")
    for s, i, y in done:
        if data[s][i]["label"] != y:
            print(f"  you: {'confidential' if y else 'fine'}  {s}/{i}  {data[s][i]['text'][:70]}")

    for name, cache in (("Kev-4B", "kev-4b__zh_criteria.json"), ("Claude", "claude-sonnet__zh_criteria.json")):
        files = {s: out / f"{f}_cache" / cache for s, f in SETS.items()}
        if all(f.exists() for f in files.values()):
            probs = {s: json.loads(f.read_text(encoding="utf-8"))["probs"] for s, f in files.items()}
            pred = [probs[s][i] >= 0.5 for s, i, _ in done]
            print(f"{name} at 0.5, scored by your labels: {agreement(human, pred)[0]}/{len(done)} right, "
                  f"{sum(h and not p for h, p in zip(human, pred))} of {sum(human)} leaks missed")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
