"""Every idea Autofit tried, per session, as a markdown log: experiment number, name, its own description, CV score and
change vs the session baseline. Reads ~/.autofit/sessions/<id>/work/*/experiments.jsonl (written by Autofit).

    .venv/bin/python scripts/autofit_ideas.py 5b8f10 03de87 04cc68 > docs/autofit-ideas.md
"""
import json
import sys
from pathlib import Path

ROOT = Path.home() / ".autofit" / "sessions"


def ideas(sid: str) -> list[dict]:
    rows = []
    for f in sorted((ROOT / sid / "work").glob("*/experiments.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return rows


def table(sid: str) -> str:
    rows = ideas(sid)
    base = next((r["metrics"]["score"] for r in rows if r["name"] == "baseline"), None)
    best = -1.0
    out = [f"## Session `{sid}` ({len(rows)} experiments)", "",
           "| # | experiment | Autofit's description | CV AUC | vs baseline | new best |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        s = (r.get("metrics") or {}).get("score")
        new = s is not None and s > best
        best = max(best, s) if s is not None else best
        d = (r.get("description") or "").replace("|", "/").replace("\n", " ")
        delta = f"{s - base:+.4f}" if s is not None and base is not None else "–"
        out.append(f"| {i} | {r['name']} | {d} | {s:.4f} | {delta} | {'yes' if new and i > 1 else ''} |"
                   if s is not None else f"| {i} | {r['name']} | {d} | failed ({r.get('status')}) | – | |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print("\n".join(table(s) for s in sys.argv[1:]))
