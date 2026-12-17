# Defender mandate — steering PRs

The defender is a Claude Code session that runs after each period's Autofit sessions. It turns the
adversary's findings into a steering change and opens a pull request. A human merges (= approves).
Design context: `docs/day3-design.md`. Decision history: `docs/day3-decisions.md`.

## Inputs
- the period's Autofit reports (`autofit-report-<session>.html`) and best pipeline code, for the fidelity
  session and the drift/null session. Sessions start with `--context "$(cat scripts/autofit_context.txt)"`,
  the same neutral text for fidelity and null/drift sessions. The adversary chooses its own actions.
- when an Autofit finding points at specific columns: `scripts/steering_validate.py --per-column` (train-only
  split) scores each source column's block alone and shows whether a steering entry covers it.
- earlier periods' findings in `docs/day3-decisions.md` and the current `steering.toml`
- training data only. **Never open holdout files (`day3/hold_*`) or tables built from them.**

## What the PR may change (enforced by `scripts/steering_guard.py` on `steer/*` branches)
| path | what |
|---|---|
| `steering.toml` | feature entries (template, args, `reason`, `source` = session + feature + AUC); `[meta].period` |
| `src/nogan_synth/steer/*` | new history-feature templates (registered in `TEMPLATES`) |
| `src/nogan_synth/sequential.py` | synthesizer mechanism changes, with rationale in the docstring |
| `src/nogan_synth/tabpfn_seq.py` | TabPFN generator mechanism changes (engine = "tabpfn") |
| `scripts/day3_prep.py` | data-prep changes the mechanism needs |
| `tests/steer/*`, `tests/test_sequential.py`, `tests/test_tabpfn_seq.py`, `tests/test_day3_prep.py` | tests for every change |
| `docs/day3-decisions.md` | the period's decision entry |
Anything else (core evaluation, referee, splits, CI itself) needs a human-written PR.

## Rules
1. **Only findings that separate beyond the noise floor**: the fidelity finding's AUC must clear the period's
   null/drift session (≈ 0.52 so far).
2. **Drift is not synth error**: a feature that also wins in the drift session goes to the window decision,
   not into `steering.toml`.
3. **Prefer repeated findings**: a finding seen in more than one session outranks a single-session one
   (the agent explores differently each time; absence of a finding is not evidence of a fix).
4. **Map to the weakest sufficient change**: existing template → new template → mechanism change.
5. **Every new template passes the contract tests** (no lookahead, deterministic, aligned) — add its case to
   `CASES` in `tests/steer/test_history_features.py`.
6. **Diagnose on training data only**: the defender's own diagnostics (step autocorrelations, block scores) run
   on the train-only fit/val split of `steering_validate.py`, never on `day3/hold_*` or `disc_*` tables.
7. **Fewer features beat more**: each context feature makes leaves purer and costs privacy (period-1 trial:
   9 features failed privacy; persistence-only passed more often).

## PR body (required sections)
1. **Findings answered** — table: session, feature, AUC, seen in which periods, noise floor.
2. **Change** — each entry or code change with its rationale; findings deliberately not answered, and why.
3. **Uncovered** — findings no template fits (for a human decision).
4. **Validation** — paste of `scripts/steering_validate.py` output (CI re-runs it): steered vs control AUC on
   the train-only split, privacy pass rate over synth seeds.
5. **Decision log** — the new `docs/day3-decisions.md` entry.

## CI (`.github/workflows/steering.yml`)
- guard: allowed paths + no holdout access in steering code (`steer/*` branches)
- tests: contract tests, sequential and prep tests
- validate: `steering_validate.py` gate — steered privacy pass rate ≥ 2/3, AUC gain > 0 vs control, TabPFN
  referee gain > 0, and MOSTLY AI accuracy drop ≤ 0.005 (the leaderboard metric); summary posted to the run


## Steering levers (steering.toml sections)

| section | what it changes | when to use |
|---|---|---|
| `[[history]]` | extra *inputs* to the transition tree (lag-k, running mean, delta, ...) | giveaway is about memory beyond one step that a tree can split on |
| `[[target]]` | what the tree *predicts* for a column (`step_change`, optionally against a `partner`) | giveaway is smooth persistence or co-movement of continuous columns: leaf draws put noise on the level, so inputs alone cannot fix it (measured: history-only steering moved james/david acf 15-25% of the gap and left co-movement untouched, docs/day3-decisions.md) |
| `[[referee]]` | frozen statistic every judge scores | **always**: add one per finding answered, keep it after the fix |
| `[generator]` | the engine itself: `tree` (default) or `tabpfn` (`tabpfn_seq.py`: TabPFN classifier per column on raw lags 1–3), plus its options (`late_weight`, `prior_match`, `softmax_temperature`) | findings the tree levers have stopped moving (multi-lag dynamics, joint sequence structure). `[[history]]`/`[[target]]` do not apply under `tabpfn`. Costs ~1.2M TabPFN tokens per synth seed in CI: run the gate with `--synth-seeds 42` first, all three seeds only if it passes |

Decide history vs target from the per-finding table in the CI summary: if a targeted finding's AUC barely
moves with `[[history]]`, the next PR should try `[[target]]` (or a new template with tests) instead.
