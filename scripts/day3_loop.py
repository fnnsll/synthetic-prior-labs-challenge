"""One period of the adversarial steering loop, in one command, ending with a full comparison.

    .venv/bin/python scripts/day3_loop.py 5                    # prep -> adversary -> defend -> gate -> compare
    .venv/bin/python scripts/day3_loop.py 5 --only gate        # rerun one stage (with --force if already done)

Stages (outputs in day3/loop/pK/):
  prep       the merged steering.toml -> base_steering.toml; arms "bare" (tree, no steering) and "merged" (base)
  adversary  Autofit fidelity (holdout vs merged arm) + drift (period K vs K-1) sessions; scores kept in state.json
  defend     headless Claude Code defender (docs/defender-prompt.md): steering/code change, tests, pr.md
  gate       CI gate on the train-only split: defender's steering.toml vs base_steering.toml -> gate.md
  compare    the defender's arm built like the others; bare / merged / PR judged on the real holdout -> comparison.md

The loop resumes from state.json: a finished stage is skipped (--force reruns it).
Keys (environment only, never files):
  TABPFN_TOKEN       TabPFN API: generator, TabPFN judge, Autofit's models (public data; private data -> local TabPFN)
  ANTHROPIC_API_KEY  Claude: the Autofit agent and the defender, both Claude Code.
                     --claude-login uses an existing Claude Code login instead (local runs without a key).
Nothing is committed, pushed or opened as a PR here; the steering-loop workflow does that after this command.
Token use per stage: docs/process.md.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
STAGES = ["prep", "adversary", "defend", "gate", "compare"]
NAMES = {"bare": "tree, no steering", "merged": "merged steering", "pr": "defender's PR"}
CLAUDE_LOGIN = False  # set from --claude-login
ITERATIONS = {"fidelity": 10, "drift": 10}  # Autofit experiments per session, set from the CLI


def claude_env() -> dict:
    """Environment for the two Claude Code agents (Autofit, defender): they authenticate with ANTHROPIC_API_KEY,
    which Claude Code uses when it is set. --claude-login keeps whatever login Claude Code already has."""
    env = dict(os.environ)
    if CLAUDE_LOGIN:
        env.pop("ANTHROPIC_API_KEY", None)
        return env
    if not env.get("ANTHROPIC_API_KEY"):
        sys.exit("set ANTHROPIC_API_KEY (Claude for the Autofit agent and the defender), or pass --claude-login")
    return env


def sh(cmd, cwd=ROOT, **kw):
    print("+", " ".join(map(str, cmd))[:300], flush=True)
    return subprocess.run(list(map(str, cmd)), cwd=cwd, check=True, **kw)


class State:
    def __init__(self, k: int):
        self.dir = ROOT / "day3" / "loop" / f"p{k}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "state.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {"done": []}

    def save(self):
        self.path.write_text(json.dumps(self.d, indent=1))


def prep(k, st):
    base = st.dir / "base_steering.toml"  # the steering in force for this period (what the defender starts from)
    shutil.copy(ROOT / "steering.toml", base)
    sh([PY, "scripts/day3_prep.py", k, "--out-dir", st.dir / "bare"])
    sh([PY, "scripts/day3_prep.py", k, "--steering", base, "--out-dir", st.dir / "merged"])


def adversary(k, st):
    import pandas as pd

    ctx = (ROOT / "scripts/autofit_context.txt").read_text().strip()
    tables = {"fidelity": (st.dir / f"merged/disc_control_{k}_steer.csv", "is_real"),
              "drift": (st.dir / f"merged/drift_{k}_steer.csv", "is_new")}
    st.d.setdefault("sessions", {})
    for name, (src, label) in tables.items():
        if name in st.d["sessions"]:
            continue
        dst = st.dir / f"autofit_{name}_{k}.csv"
        pd.read_csv(src).rename(columns={label: "label"}).to_csv(dst, index=False)
        out = sh(["autofit", "start", dst.name, "--target", "label", "--task", "classification", "--metric", "roc_auc",
                  "--drop", "group_id", "--max-iterations", ITERATIONS[name], "--context", ctx, "--json"],
                 cwd=st.dir, capture_output=True, text=True, env=claude_env()).stdout  # reports land in st.dir
        st.d["sessions"][name] = json.loads(out)["session_id"]
        st.save()
    st.d["autofit"] = {}
    for name, sid in st.d["sessions"].items():  # wait until finished (autofit wait returns at each progress step)
        while True:
            sh(["autofit", "wait", "-s", sid], cwd=st.dir, capture_output=True, env=claude_env())
            s = json.loads(sh(["autofit", "status", "-s", sid, "--json"], cwd=st.dir, capture_output=True,
                              text=True).stdout)
            if s["finished"] or s["paused"] or s["last_error"]:
                if not s["finished"]:
                    sys.exit(f"autofit session {sid} stopped: paused={s['paused']} error={s['last_error']}")
                break
        best = s.get("best") or {}
        st.d["autofit"][name] = dict(session=sid, baseline=s["baseline_score"], best=best.get("score"),
                                     best_experiment=best.get("name"), best_description=best.get("description"))


def defend(k, st):
    prompt = (ROOT / "docs/defender-prompt.md").read_text().format(
        k=k, dir=st.dir.relative_to(ROOT), sessions=json.dumps(st.d.get("sessions", {})))
    sh(["claude", "-p", prompt, "--permission-mode", "acceptEdits",
        "--allowedTools", "Read,Edit,Write,Grep,Glob,Bash(.venv/bin/python:*),Bash(git diff:*),Bash(git status:*)"],
       env=claude_env())


def gate(k, st, seeds="42"):
    # a TabPFN-engine arm costs ~1.2M tokens per seed; arms are cached (steering_validate.cached_synth), so the
    # defender's draft gate and this one pay once
    r = subprocess.run([PY, "scripts/steering_validate.py", "steering.toml", "--base", st.dir / "base_steering.toml",
                        "--tabpfn", "--synth-seeds", seeds, "--summary", st.dir / "gate.md"], cwd=ROOT)
    if not (st.dir / "gate.md").exists():  # crashed (e.g. TabPFN 429 daily quota): no verdict, stage not done
        sys.exit(f"gate did not finish (exit {r.returncode}); rerun with --only gate")
    st.d["gate_passed"] = r.returncode == 0 and "❌" not in (st.dir / "gate.md").read_text()


def per_arm(df):
    """compare.csv (one row per arm and qa seed) -> one row per arm."""
    agg = {c: "first" for c in ("auc_base", "auc_ref", "tabpfn") if c in df}
    agg.update(accuracy="mean", dcr_share="mean", nndr="min", privacy_ok="mean")
    return df.groupby("arm", sort=False).agg(agg)


def compare(k, st):
    import pandas as pd

    same = (ROOT / "steering.toml").read_bytes() == (st.dir / "base_steering.toml").read_bytes()
    if not same:  # the defender's arm, built exactly like the others (skipped when it changed nothing: no tokens)
        sh([PY, "scripts/day3_prep.py", k, "--steering", ROOT / "steering.toml", "--out-dir", st.dir / "pr"])
    arms = [f"bare={st.dir / 'bare'}", f"merged={st.dir / 'merged'}"] + ([] if same else [f"pr={st.dir / 'pr'}"])
    sh([PY, "scripts/day3_period_eval.py", k, *arms, "--referee", ROOT / "steering.toml", "--tabpfn",
        "--out", st.dir / "compare.csv"])
    t = per_arm(pd.read_csv(st.dir / "compare.csv"))
    (st.dir / "comparison.md").write_text(comparison_md(k, t, st.d, NAMES, same))


def comparison_md(k, t, state, names, same=False) -> str:
    """The period's result in one page: every arm on the real holdout, deltas, Autofit, gate verdict."""
    rows = ["| arm | local judge AUC | + referee features | TabPFN judge AUC | MOSTLY AI accuracy | dcr_share | privacy |",
            "|---|---|---|---|---|---|---|"]
    for arm, r in t.iterrows():
        rows.append(f"| {names.get(arm, arm)} | {r.auc_base:.3f} | {r.auc_ref:.3f} | {r.get('tabpfn', float('nan')):.3f} "
                    f"| {r.accuracy:.3f} | {r.dcr_share:.3f} | {r.privacy_ok:.0%} |")
    out = [f"# Period {k}: comparison on the real period-{k} holdout", "",
           "AUC: how easily a judge tells real from synthetic (0.5 = indistinguishable; lower is better). "
           "Privacy: share of MOSTLY AI qa seeds passing dcr_share <= 0.519 and nndr_ratio >= 0.54.", "", *rows, ""]
    arms = list(t.index)
    for a, b in zip(arms, arms[1:]):
        d = t.loc[b] - t.loc[a]
        out.append(f"- {names.get(a, a)} -> {names.get(b, b)}: local judge {d.auc_base:+.3f}, TabPFN judge "
                   f"{d.get('tabpfn', float('nan')):+.3f}, accuracy {d.accuracy:+.3f}")
    if same:
        out.append("- the defender changed nothing: no PR arm")
    out += ["", "## Autofit (adversary)", "", "| session | baseline AUC | best AUC | best experiment |", "|---|---|---|---|"]
    for name, a in state.get("autofit", {}).items():
        best = f"{a['best']:.3f}" if a.get("best") is not None else "-"
        out.append(f"| {name} ({a['session']}) | {a['baseline']:.3f} | {best} "
                   f"| {a['best_experiment']}: {a['best_description'] or ''} |")
    verdict = {True: "PASS", False: "FAIL", None: "not run"}[state.get("gate_passed")]
    out += ["", f"## CI gate (train-only split): {verdict}", "", "Details: `gate.md`; defender's PR body: `pr.md`.", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("k", type=int, help="period")
    ap.add_argument("--only", choices=STAGES, help="run just this stage")
    ap.add_argument("--force", action="store_true", help="rerun stages already marked done")
    ap.add_argument("--gate-seeds", default="42", help="gate synth seeds (each TabPFN-engine arm ~1.2M tokens/seed)")
    ap.add_argument("--claude-login", action="store_true",
                    help="agents use Claude Code's existing login instead of ANTHROPIC_API_KEY")
    ap.add_argument("--autofit-iterations", type=int, default=10,
                    help="Autofit experiments in the fidelity session (~0.1M TabPFN tokens each)")
    ap.add_argument("--drift-iterations", type=int, default=10, help="Autofit experiments in the drift session")
    a = ap.parse_args()
    global CLAUDE_LOGIN
    CLAUDE_LOGIN = a.claude_login
    ITERATIONS.update(fidelity=a.autofit_iterations, drift=a.drift_iterations)
    if not os.environ.get("TABPFN_TOKEN"):
        sys.exit("set TABPFN_TOKEN (TabPFN API key)")
    st = State(a.k)
    for stage in [a.only] if a.only else STAGES:
        if stage in st.d["done"] and not a.force:
            print(f"= {stage} already done for period {a.k} (--force to redo)")
            continue
        fn = globals()[stage]
        fn(a.k, st, a.gate_seeds) if stage == "gate" else fn(a.k, st)
        if stage not in st.d["done"]:
            st.d["done"].append(stage)
        st.save()
    if (st.dir / "comparison.md").exists():
        print((st.dir / "comparison.md").read_text())


if __name__ == "__main__":
    main()
