"""CI guard for steering PRs: the diff stays inside the defender's allowed paths, and steering code
never reads holdout files. Exit 1 on violation.

    python scripts/steering_guard.py origin/main     # compares HEAD against the given base
"""
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

ALLOWED = [
    "steering.toml",
    "src/nogan_synth/steer/*",
    "src/nogan_synth/sequential.py",
    "src/nogan_synth/tabpfn_seq.py",
    "scripts/day3_prep.py",
    "tests/steer/*",
    "tests/test_sequential.py",
    "tests/test_tabpfn_seq.py",
    "tests/test_day3_prep.py",
    "docs/day3-decisions.md",
]
# steering code must not touch holdouts or the period runner's outputs
HOLD_PATTERN = re.compile(r"""hold_\d|hold_\{|["']day3/""")
SCANNED = ["src/nogan_synth/steer", "src/nogan_synth/sequential.py", "src/nogan_synth/tabpfn_seq.py"]


def changed_files(base: str) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-only", f"{base}...HEAD"],
                         capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f]


def violations(files: list[str]) -> list[str]:
    bad = [f"outside allowed paths: {f}" for f in files
           if not any(fnmatch.fnmatch(f, p) for p in ALLOWED)]
    for root in SCANNED:
        for path in [Path(root)] if Path(root).is_file() else Path(root).rglob("*.py"):
            for i, line in enumerate(path.read_text().splitlines(), 1):
                if HOLD_PATTERN.search(line):
                    bad.append(f"holdout access in {path}:{i}: {line.strip()}")
    return bad


if __name__ == "__main__":
    bad = violations(changed_files(sys.argv[1] if len(sys.argv) > 1 else "origin/main"))
    print("\n".join(bad) or "steering guard: ok")
    sys.exit(1 if bad else 0)
