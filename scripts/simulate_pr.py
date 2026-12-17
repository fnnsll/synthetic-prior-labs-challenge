"""Simulate one period's steering PR end to end, without touching this checkout: what the steering-loop workflow would
open as a PR, produced locally in a sandbox copy.

    TABPFN_TOKEN=... .venv/bin/python scripts/simulate_pr.py 5 --autofit-iterations 30 --claude-login \\
        --seed-prep ../synthetic/day3/loop/p5/bare ../synthetic/day3/loop/p5/steered

Writes sim/p<K>-<time>/ (git-ignored):
  run.log    every command and its output, all stages
  pr.patch   the defender's change against this checkout (steering.toml, src/, tests/, docs/)
  PR.md      the PR as the workflow would open it: title, defender's pr.md, gate.md, comparison.md, the patch
  repo/      the sandbox copy the loop ran in (its day3/loop/p<K>/ holds state.json, Autofit reports, csvs)

Keys come from the environment only. TABPFN_TOKEN_ADVERSARY, if set, is used for the Autofit stage instead of
TABPFN_TOKEN, to spread the stages over two daily quotas (5M tokens per key per day).
--seed-prep copies an existing prep (bare and merged arm dirs, built with this same steering.toml) instead of
spending ~1.2M tokens rebuilding it. The loop resumes: rerun with --resume sim/p<K>-<time> after a quota stop.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PR_PATHS = ["steering.toml", "src", "tests", "docs", "scripts"]  # what a steering PR may change (guard enforces more)


def run(cmd, log, cwd, env=None) -> int:
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:  # tee: log file and console
            f.write(line)
            f.flush()
            sys.stdout.write(line)
        return p.wait()


def sandbox(dst: Path):
    """Copy of this checkout without venv, data, caches or old loop outputs; heavy shared things are symlinked."""
    shutil.copytree(ROOT, dst, symlinks=True, ignore=shutil.ignore_patterns(
        ".venv", "csv", "sim", "cache", "loop", "__pycache__", ".git", ".pytest_cache"))
    for name in (".venv", "csv"):
        (dst / name).symlink_to(ROOT / name)
    (ROOT / "day3/cache").mkdir(parents=True, exist_ok=True)
    (dst / "day3/cache").symlink_to(ROOT / "day3/cache")  # arm cache is keyed by file contents: safe to share


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("k", type=int)
    ap.add_argument("--autofit-iterations", type=int, default=30)
    ap.add_argument("--drift-iterations", type=int, default=10)
    ap.add_argument("--gate-seeds", default="42")
    ap.add_argument("--claude-login", action="store_true", help="agents use the local Claude Code login")
    ap.add_argument("--seed-prep", nargs=2, metavar=("BARE", "MERGED"), help="reuse an existing prep")
    ap.add_argument("--resume", type=Path, help="continue an earlier simulation directory")
    a = ap.parse_args()
    if not os.environ.get("TABPFN_TOKEN"):
        sys.exit("set TABPFN_TOKEN")

    out = a.resume or ROOT / "sim" / f"p{a.k}-{time.strftime('%Y%m%d-%H%M%S')}"
    repo, log = out / "repo", out / "run.log"
    if not a.resume:
        out.mkdir(parents=True)
        sandbox(repo)
        if a.seed_prep:
            d = repo / f"day3/loop/p{a.k}"
            d.mkdir(parents=True)
            shutil.copy(repo / "steering.toml", d / "base_steering.toml")
            for name, src in zip(("bare", "merged"), a.seed_prep):
                shutil.copytree(src, d / name)
            (d / "state.json").write_text('{"done": ["prep"]}')
    loop = [".venv/bin/python", "scripts/day3_loop.py", a.k, "--gate-seeds", a.gate_seeds,
            "--autofit-iterations", a.autofit_iterations, "--drift-iterations", a.drift_iterations]
    if a.claude_login:
        loop.append("--claude-login")

    env = dict(os.environ)
    if env.get("TABPFN_TOKEN_ADVERSARY"):  # adversary on its own key; the rest on TABPFN_TOKEN
        rc = run(loop + ["--only", "prep"], log, repo, env) or run(
            loop + ["--only", "adversary"], log, repo, {**env, "TABPFN_TOKEN": env["TABPFN_TOKEN_ADVERSARY"]})
        if rc:
            sys.exit(f"stopped (exit {rc}); see {log}")
    env.pop("TABPFN_TOKEN_ADVERSARY", None)
    rc = run(loop, log, repo, env)  # remaining stages (finished ones are skipped)

    diffs = [subprocess.run(["diff", "-ruN", "-x", "__pycache__", "-x", "*.pyc", "-x", "training-logs",
                             f"a/{p}", f"b/{p}"], cwd=out, capture_output=True, text=True).stdout
             for p in PR_PATHS if _link(out, p)]
    (out / "pr.patch").write_text("".join(diffs))
    d = repo / f"day3/loop/p{a.k}"
    part = lambda n: (d / n).read_text() if (d / n).exists() else f"_{n} not produced (see run.log)_\n"
    (out / "PR.md").write_text("\n".join([
        f"# Steering PR, period {a.k} (simulated)", "",
        f"Autofit: {a.autofit_iterations} fidelity / {a.drift_iterations} drift experiments. Loop exit code {rc}. "
        f"Full log: `run.log`.", "", part("pr.md"), "## CI gate", "", part("gate.md"), part("comparison.md"),
        "## Diff", "", "```diff", "".join(diffs) or "(no change)", "```", ""]))
    print(f"\nsimulation {'finished' if rc == 0 else f'stopped (exit {rc})'}: {out}/PR.md")
    sys.exit(rc)


def _link(out: Path, p: str) -> bool:
    """a/<p> -> this checkout, b/<p> -> sandbox, so the patch has git-style a/ b/ paths."""
    for side, base in (("a", ROOT), ("b", out / "repo")):
        (out / side).mkdir(exist_ok=True)
        if not (out / side / p).exists():
            (out / side / p).symlink_to(base / p)
    return True


if __name__ == "__main__":
    main()
