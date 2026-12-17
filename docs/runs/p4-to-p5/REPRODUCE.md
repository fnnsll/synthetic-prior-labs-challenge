# Reproduce the day 4 → day 5 run

This folder holds every log and output of one full loop for period 5: Autofit at 30 experiments, the defender's PR,
the CI gate, and the comparison on the real period-5 holdout. What it found: [`../../explainer.html`](../../explainer.html).

## 1. Set up (fish shell; bash works the same apart from `set -x`)

```fish
git clone <this repo> synthetic-autofit-loop; cd synthetic-autofit-loop
uv sync                                                   # Python 3.12 env from uv.lock
uv tool install --exclude-newer 2026-12-08 "git+https://github.com/PriorLabs/autofit#subdirectory=plugins/autofit"
npm install -g @anthropic-ai/claude-code                  # the defender (and Autofit's agent) are Claude Code
```

## 2. Pull the data (public MOSTLY AI Prize files; never committed)

```fish
uv run python scripts/ingest_prize_eval.py                # -> csv/prize/stage1/*.csv.gz
mkdir -p csv; zcat csv/prize/stage1/sequential-training.csv.gz > csv/sequential-training.csv
```

The loop splits `sequential-training.csv` into periods itself (`scripts/day3_prep.py`): period 5 trains on periods
1–5 minus a group-level holdout; only the `compare` stage scores against that holdout.

## 3. Keys (environment only, never files)

```fish
set -x TABPFN_TOKEN <TabPFN API key>                      # generator, judges, Autofit's models
set -x ANTHROPIC_API_KEY <Anthropic key>                  # or pass --claude-login to use a Claude Code login
```

## 4. Run the simulation

```fish
.venv/bin/python scripts/simulate_pr.py 5 --autofit-iterations 30 --drift-iterations 10
```

It copies the repo to `sim/p5-<time>/repo/`, runs `scripts/day3_loop.py 5` there (prep → adversary → defend → gate →
compare), and writes `run.log`, `pr.patch` and `PR.md` next to it. Your checkout is not changed.

Cost (TabPFN tokens are estimates from this run; the free tier allows 5M per key per day):

| stage | TabPFN tokens | Claude |
|---|---|---|
| prep (bare tree arm + merged TabPFN arm) | ~1.2M | – |
| adversary (Autofit 30 fidelity + 10 drift experiments) | ~4M | Autofit's agent |
| defend (incl. its draft gate) | up to ~2.8M | one defender session |
| gate (2 TabPFN arms + TabPFN judge, seed 42) | 2.85M (measured, key 1) | – |
| compare (PR arm + 3-arm judging) | 1.54M (measured, key 1) | – |

That is more than one key's daily 5M. When a stage stops on HTTP 429, wait for 00:00 UTC (or switch key) and resume:

```fish
.venv/bin/python scripts/simulate_pr.py 5 --resume sim/p5-<time>
.venv/bin/python scripts/day3_loop.py 5 --only gate       # or one stage, run inside sim/p5-<time>/repo
```

## What differed in the recorded run (honest log)

- **Prep was reused**, not rebuilt: `--seed-prep` copied the period-5 `bare/` and `steered/` arms from the
  development repo, built with the same `steering.toml`, `src/` and `day3_prep.py` (checked byte-identical).
  Saved ~1.2M tokens. Run without `--seed-prep` to rebuild.
- **Key 2 hit its daily limit** during the defender's draft gate (HTTP 429 in `gate_draft.log`). The defender
  reported this and marked its PR as not gated.
- **The key split didn't work for Autofit:** `TABPFN_TOKEN_ADVERSARY` (key 1) was set for the adversary stage, but
  key 1's counter didn't move; all of it was charged to key 2. Cause not checked.
- **The gate first "failed" by crashing** on the same 429; `day3_loop.py` then marked it done. Fixed (a gate with no
  `gate.md` now stops the loop), state reset, and the gate and comparison were rerun on key 1 with
  `day3_loop.py 5 --only gate` / `--only compare` inside the sandbox. Their output is appended to `run.log`.

## Files

| file | what |
|---|---|
| `run.log` | every command and its output, all stages |
| `PR.md` | the PR as the steering-loop workflow would open it |
| `pr.patch` | the defender's change against the base |
| `pr.md` | the defender's own PR body |
| `steering_pr.toml` / `base_steering.toml` | the steering after / before the PR |
| `gate.md`, `gate_draft.log` | the CI gate (train-only split) and the defender's quota-stopped draft |
| `comparison.md`, `compare.csv` | every arm on the real period-5 holdout |
| `state.json` | loop state: stages done, Autofit sessions and scores, gate verdict |
| `autofit-report-66f3f9.html`, `autofit-report-4385b7.html` | Autofit's fidelity (30) and drift (10) reports |
| `autofit-ideas-66f3f9.md` | every idea Autofit tried, in order (`scripts/autofit_ideas.py`) |
