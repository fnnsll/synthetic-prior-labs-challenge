# synthetic-autofit-loop

A standalone CI loop that improves a sequential synthetic-data generator against an adversary. Built for Prior Labs'
Advent of TabPFN-4, Day 3, Track B (Autofit in a real workflow).

One command runs one period: generate synthetic sequences → **Autofit** tries to tell them from real ones → a
**defender agent** turns its findings into a change → a **CI gate** accepts it only if the synthetic data gets harder
to detect without losing privacy or accuracy → a **full comparison** of every arm on the real holdout. A human merges.

```fish
.venv/bin/python scripts/day3_loop.py 5        # prep -> adversary -> defend -> gate -> compare
```

Every number below is measured unless marked otherwise. AUC is how well a judge separates real from synthetic: 0.5
means indistinguishable, so lower is better.

## How the process works

The data is the public MOSTLY AI Prize sequential set: groups of up to 10 records with 10 columns (7 numeric, 3
categorical). We split it into periods ("days") and run one loop per period. Each loop is one command,
`scripts/day3_loop.py K`, with five stages:

| # | stage | who | what happens |
|---|---|---|---|
| 1 | prep | script | Build synthetic data with the steering currently merged, plus an unsteered baseline. |
| 2 | adversary | Autofit | Autofit builds TabPFN-4 models to separate the real holdout from synthetic (fidelity), and this period from the last (drift, a control). |
| 3 | defend | Claude Code | A headless defender reads Autofit's reports, diagnoses on training data only, and edits `steering.toml`. Output: a PR. |
| 4 | gate | CI | Old vs new steering on a train-only split: two judges must get worse at detection, privacy must hold, accuracy may drop ≤ 0.005. |
| 5 | compare | script | All arms scored once on the real holdout. A human reads it and merges or not. |

**What the defender is allowed to change.** `steering.toml` has four levers, each a small, reviewable entry:

| lever | what it does | example |
|---|---|---|
| `[[history]]` | extra inputs for the generator | a partner column's last step |
| `[[target]]` | predict a step change instead of a level | keeps persistence and co-movement |
| `[[referee]]` | a frozen finding the gate re-measures every time | James's lag-3 step reversal |
| `[generator]` | which generator and its options | `engine = "tabpfn"`, `lags = 4` |

**Safety rails:**
- **The defender never sees the holdout.** It diagnoses on a train-only split; only stage 5 touches the holdout.
- **Privacy is fixed, not steered:** every arm goes through the same selection step, and the gate requires MOSTLY AI's
  distance checks (dcr_share ≤ 0.519, nndr_ratio ≥ 0.54).
- **A guard limits what a PR may touch** (`scripts/steering_guard.py`), and every PR reruns the tests.
- **Keys come from the environment only.** TabPFN for the generator, judges and Autofit's models; Anthropic for the
  two agents.

## The example: day 4 → day 5

`day3/loop/p5/` is one complete example of the output. Period 5 (MOSTLY AI Prize sequential data, 10,000 training
groups, 2,000 real holdout groups), comparing the day-4 merged generator with the day-5 one
([`comparison.md`](day3/loop/p5/comparison.md)).

**Every arm on the real period-5 holdout** (AUC: how easily a judge tells real from synthetic; 0.5 = indistinguishable,
lower is better):

| arm | local judge AUC | + 19 frozen findings | TabPFN judge AUC | MOSTLY AI accuracy | privacy (qa seeds) |
|---|---|---|---|---|---|
| tree, no steering | 0.952 | 0.991 | 0.9996 | 0.890 | 1/2 |
| day 4 merged: tree + PRs 01–02 | 0.866 | 0.884 | 0.990 | 0.881 | 2/2 |
| **day 5 merged: TabPFN + group length** | **0.680** | **0.727** | **0.784** | **0.906** | **2/2** |

**Gains from day 4 to day 5:**

| measure | day 4 | day 5 | change |
|---|---|---|---|
| TabPFN judge AUC | 0.990 | 0.784 | −0.207 |
| local judge AUC | 0.866 | 0.680 | −0.185 |
| local judge + frozen findings | 0.884 | 0.727 | −0.157 |
| MOSTLY AI accuracy | 0.881 | 0.906 | +0.025 |
| Autofit fidelity, baseline AUC | 0.990 | 0.786 | −0.204 |
| Autofit fidelity, best AUC after 10 experiments | 0.993 | 0.792 | −0.201 |

Autofit's day-5 drift session (period 5 vs 4, real vs real) found nothing: 0.517, within noise. So its remaining
fidelity finding is a synthesis error. That finding is the per-position step changes of the numeric columns, worth
+0.005, and it's what the next defender PR would target.

The change that made day 5 is [demo PR 04](docs/demo-prs/04-tabpfn-generator.md): switch the generator from a tree
chain to TabPFN classifiers, conditioned on the group's length.

## One full loop: the defender's PR on period 5

We ran the full loop for period 5 on top of the day-5 merged generator, with Autofit raised to 30 experiments, as a
simulated PR (`scripts/simulate_pr.py`, in a sandbox copy of the repo). Logs, PR and patch:
[`docs/runs/p4-to-p5/`](docs/runs/p4-to-p5/REPRODUCE.md).

**What Autofit found.** Autofit's own CV AUC on the fidelity table (real holdout vs the merged generator), experiment
by experiment; `best` is its best so far, the baseline is 0.786.

```mermaid
xychart-beta
    title "Autofit CV AUC per experiment (fidelity, period 5)"
    x-axis "experiment" 1 --> 30
    y-axis "CV AUC" 0.75 --> 0.81
    line "experiment" [0.7863, 0.7845, 0.7845, 0.7849, 0.7554, 0.7814, 0.7597, 0.7861, 0.7906, 0.7871, 0.79, 0.7915, 0.7894, 0.7898, 0.7896, 0.7906, 0.7959, 0.7958, 0.7933, 0.7966, 0.7916, 0.795, 0.7942, 0.8014, 0.7996, 0.8009, 0.8007, 0.7952, 0.8027, 0.8026]
    line "best" [0.7863, 0.7863, 0.7863, 0.7863, 0.7863, 0.7863, 0.7863, 0.7863, 0.7906, 0.7906, 0.7906, 0.7915, 0.7915, 0.7915, 0.7915, 0.7915, 0.7959, 0.7959, 0.7959, 0.7966, 0.7966, 0.7966, 0.7966, 0.8014, 0.8014, 0.8014, 0.8014, 0.8014, 0.8027, 0.8027]
```

| new best at | idea (Autofit's name) | CV AUC | vs baseline |
|---|---|---:|---:|
| #9 | step changes at each position | 0.7906 | +0.004 |
| #12 | second-order step changes | 0.7915 | +0.005 |
| #17 | correlation between columns within a group | 0.7959 | +0.010 |
| #20 | correlation of step changes | 0.7966 | +0.010 |
| #24 | numeric columns explained by a category (eta²) | 0.8014 | +0.015 |
| **#29** | **the same, John's category only** | **0.8027** | **+0.016** |

The drift session (period 5 vs period 4, real vs real) stayed at 0.49–0.52, so none of these is drift between periods.

**What the defender did.** It changed one setting and added two frozen findings:

```toml
[generator]
lags = 4        # was 3: a step change 3 back needs the value 4 back
```

Its reasoning: the strongest real step reversal (James, lag 3) is out of the generator's reach with only 3 lags. That
targets a regression we had logged when switching from the tree generator to TabPFN. It also guessed that the change
might fix the category finding; it marked that as untested. Its draft gate hit the TabPFN daily quota, and it said so
and marked the PR "not gated" rather than claiming a result.

**The CI gate** (training split, seed 42):

| | local judge | TabPFN judge | accuracy | privacy |
|---|---:|---:|---:|---|
| current steering | 0.764 | 0.825 | 0.925 | pass |
| **defender's PR** | **0.689** | **0.763** | **0.929** | **pass** |

All four checks pass. Per frozen finding (univariate AUC, floor ≈ 0.50–0.51):

| finding | before | after | |
|---|---:|---:|---|
| James lag-3 autocorrelation | 0.659 | 0.559 | fixed most of the gap |
| James lag-3 step reversal | 0.598 | 0.510 | at the floor |
| David lag-3 step reversal | 0.552 | 0.512 | at the floor |
| James lag-4 step reversal | 0.585 | 0.575 | barely moved |
| Mike explained by John's category | 0.561 | 0.554 | barely moved |

So the change did what it was designed for, and the defender's guess about the category finding was wrong. That
finding is the obvious target for the next period.

**The comparison on the real period-5 holdout:**

| arm | local judge | TabPFN judge | MOSTLY AI accuracy | privacy |
|---|---:|---:|---:|---|
| tree generator, no steering | 0.952 | 1.000 | 0.890 | 1 of 2 seeds |
| merged steering (TabPFN + group length) | 0.680 | 0.784 | 0.906 | 2 of 2 |
| **defender's PR (+ `lags = 4`)** | **0.617** | **0.717** | **0.906** | **2 of 2** |

The holdout agrees with the gate: −0.064 on the local judge and −0.067 on the TabPFN judge, accuracy unchanged.

## Gains across the training run

Real holdout of each period; every number measured.

| period | arm | local judge AUC | TabPFN judge AUC | accuracy | Autofit fidelity baseline |
|---|---|---|---|---|---|
| 3 | tree, no steering | 0.956 | 0.9997 | 0.893 | |
| 3 | tree + early steering (before PR 01) | 0.902 | 0.993 | 0.885 | 0.994 |
| 4 | tree, no steering | 0.951 | 0.999 | 0.897 | |
| 4 | tree + early steering | 0.880 | 0.991 | 0.887 | |
| 4 | tree + PR 01 | 0.854 | 0.990 | 0.887 | 0.990 |
| 5 | tree + PRs 01–02 (day-4 merged) | 0.866 | 0.990 | 0.881 | |
| 5 | **TabPFN + length (PR 04, day-5 merged)** | **0.680** | **0.784** | **0.906** | **0.786** |

Steering the tree lowered the local judge steadily, but never moved the TabPFN judge below 0.99, and cost accuracy.
Changing the generator moved both judges and raised accuracy.

**The PRs behind it** ([`docs/demo-prs/`](docs/demo-prs/)), each gated on a training-only split:

| PR | change | gate result |
|---|---|---|
| 01 | tree: steps 2–3 back as inputs | judge 0.939 → 0.927 |
| 02 | tree: predict co-movement of steps | first rejected (accuracy 0.905 → 0.775); fixed: 0.937 → 0.932 |
| 03 | tree: condition on group length | 0.929 → 0.919, accuracy +0.005 |
| 04 | TabPFN generator + group length | 0.935 → 0.759, TabPFN judge 0.997 → 0.832, accuracy +0.012 |

## What the results support

Every number measured. Holdout columns: real period-5 holdout, as in the example. Finding columns: univariate
real-vs-synthetic AUC of two frozen findings on the period-4 training split, from the
[PR 04 gate](docs/demo-prs/04-tabpfn-generator.md). The real-vs-real floor is about 0.51; higher means the finding
still gives the data away.

| generator | TabPFN judge (holdout) | local judge (holdout) | accuracy (holdout) | james lag-3 step reversal | sarah missing count | Autofit: best gain over its baseline |
|---|---|---|---|---|---|---|
| tree, no steering | 0.9996 | 0.952 | 0.890 | – | – | – |
| tree + steering | 0.990 | 0.866 | 0.881 | **0.509** | 0.627 | +0.003 (day 4, 0.990 → 0.993) |
| TabPFN + group length | **0.784** | **0.680** | **0.906** | 0.594 | **0.518** | +0.005 (day 5, 0.786 → 0.792) |

Tree + steering is PRs 01–02 on the holdout and PR 01 on the training split. The finding columns weren't measured for
the unsteered tree.

What this supports:
- **Steering a weak generator gave steady but capped gains.** On the tree, steering lowered the local judge
  (0.95 → 0.87) and fixed each finding it targeted. For example, James's lag-3 step reversal reached the floor: 0.509.
  The strongest judge barely moved (TabPFN 0.9996 → 0.990), and accuracy fell. The model class set the ceiling.
- **The loop's largest gain came from its diagnosis.** Tracing late-step drift led to a structural cause: group length
  predicts content from step 0, and the generators ignored it. For James, Emily and Lucas, step-0 TVD between long
  and short groups is 0.61–0.72, against about 0.05 for a random split; see
  [PR 03, the length finding](docs/demo-prs/03-tree-length.md). Fixing that and switching to TabPFN
  ([PR 04](docs/demo-prs/04-tabpfn-generator.md)) moved every judge and raised accuracy. Prior-shift calibration
  alone did nothing (single-column accuracy 0.9472 → 0.9474), so the gain is from conditioning on length, not
  from calibration.
- **Steering still has work on the stronger generator.** TabPFN + length fixes findings the tree never did (Sarah's
  missingness 0.627 → 0.518). But it regresses on the multi-step dynamics the tree steering had fixed: James's lag-3
  step reversal goes 0.509 → 0.594. Autofit's only lead on day 5 is per-position step changes (+0.005), which points
  the same way. The frozen findings carry over between generators, so the next PR had a concrete target. The
  [full loop above](#one-full-loop-the-defenders-pr-on-period-5) is that PR: one structural setting (`lags = 4`),
  aimed at the lag-3 finding, took the TabPFN judge from 0.784 to 0.717 on the holdout. We had expected smaller gains
  on the stronger generator; that expectation was wrong for this step.
- **Autofit is budget-bound.** At 10 experiments its increments were small on both generators (+0.003, +0.005,
  within about one standard error at 4,000 rows). Its best gain grows with experiments: +0.005 at 10, +0.010 at 20,
  +0.016 at 30 (the 30-experiment run is a fresh session on the same table), with new kinds of finding each time
  (step changes, then cross-column correlation, then category effects). Every run had its best near its end. Its value
  was naming families of findings; the defender's train-only check, not Autofit's score, decides what counts. Its
  baseline AUC is the better summary of difficulty: 0.990 on the tree, 0.786 on TabPFN + length.
- **The gate needs an accuracy check and real verdicts.** Judges alone passed a change that cost 0.13 accuracy, so
  the gate checks accuracy too. The full loop found one more gap: a gate that crashed (on a quota error) was recorded
  as a failure. It now stops the loop instead.

## Caveats

- The full loop's gate used one synthesis seed (42), and its holdout comparison one synthesis per arm (scored with two
  MOSTLY AI seeds). Seeds 7 and 11 would firm it up.
- The PR arm's nearest-neighbour ratio on the training split is 54.9 (control 0.91). It passes, but values that large
  also appear on the holdout for the merged arm (10.9), so the metric seems unstable with a near-zero divisor. Not
  investigated.
- Prep for that run was reused from an identical earlier build (same steering, code and script) to save ~1.2M tokens.
- The TabPFN key split didn't apply to Autofit: all its usage landed on the second key. Cause not checked.
- That run used about 9.4M TabPFN tokens in total (key 2 ≈ 5M to its daily limit, key 1 2.85M gate + 1.54M compare),
  more than one key's 5M daily allowance.
- The defender found that `steering_diagnose.py` ignores `[generator]`, so its diagnosis tables describe the tree
  generator. Not yet fixed.

## Where Autofit works

Autofit is the adversary, in the `adversary` stage only. It runs two sessions per period. Each is an agent that
engineers features and fits TabPFN-4 models for 10 experiments, scored by ROC AUC:

| session | table it gets (one row per group, wide format) | question | used for |
|---|---|---|---|
| **fidelity** | real period-K holdout (label 1) vs synthetic from the merged generator (label 0) | what gives the synthetic data away? | the defender's findings |
| **drift** | real period K (label 1) vs real period K−1 (label 0) | did the real data change? | a finding that also wins here is drift, not a synthesis error |

**More experiments surface more.** Every session's best idea came in its last few experiments: #8, #10 and #9 of 10.
Continuing day 5's session by 10 more experiments raised its best from +0.005 to +0.010 over baseline, with three new
bests. It also named findings the first 10 missed: timing of Sarah's non-zero events, co-movement across all 21
numeric pairs, and a `-1` sentinel code in Mike. James's lag-3 step reversal still didn't surface. Every idea, per
session, with the demonstration: [`docs/autofit-ideas.md`](docs/autofit-ideas.md).

Both sessions get the same neutral instructions (`scripts/autofit_context.txt`). The defender reads Autofit's reports;
it never opens the holdout. Autofit does not judge PRs: the gate and the comparison use fixed judges, so a PR cannot
win by gaming the adversary.

## What one run generates

In `day3/loop/pK/`:

| file | stage | what it is |
|---|---|---|
| `base_steering.toml` | prep | the merged steering the period starts from |
| `bare/`, `merged/` | prep | synthetic groups from the tree with no steering and from the merged generator, plus the holdout (git-ignored) |
| `autofit_fidelity_K.csv`, `autofit_drift_K.csv` | adversary | the exact tables Autofit gets |
| `autofit-report-<id>.html` | adversary | Autofit's report per session: experiments, scores, the features that separate |
| `state.json` | all | stages done, Autofit sessions and scores (the run resumes from it) |
| `pr.md` + the change to `steering.toml`, `src/`, `tests/` | defend | the defender's PR, within allowed paths (`scripts/steering_guard.py`) |
| `gate.md` | gate | the gate's four checks and the per-finding table |
| `pr/`, `compare.csv`, **`comparison.md`** | compare | the PR's arm, and every arm on the real holdout: the end result |

The synthetic data has the same format as the input: `group_id` plus 10 columns, 5 to 10 rows per group.

## Generators and gate

- **Generators**, set by `[generator]` in `steering.toml`:
  - `tree`: an autoregressive decision-tree chain that draws real training values from leaves.
  - `tabpfn` (current): one TabPFN classifier per column, on lags 1–3, the step, the columns already drawn and the
    group length.
  - Every arm then goes through a privacy step: 8× oversampling, then selection against a held-back real reference.
- **CI gate** (`scripts/steering_validate.py`): PR vs merged steering, on a split of the training data. It passes
  only if all four hold:
  1. privacy passes on at least 2/3 of seeds (dcr_share ≤ 0.519, nndr_ratio ≥ 0.54);
  2. the local judge's AUC falls;
  3. the TabPFN judge's AUC falls;
  4. MOSTLY AI accuracy drops by at most 0.005.

## Keys

| variable | used by |
|---|---|
| `TABPFN_TOKEN` | generator, TabPFN judge, Autofit's models (TabPFN API) |
| `ANTHROPIC_API_KEY` | both Claude Code agents: Autofit's agent and the defender (local alternative: `--claude-login`) |

Keys live only in the environment or GitHub secrets, never in files. The TabPFN API is acceptable here because the
data is public; private data needs a local TabPFN.

## Run

**GitHub Actions:** add the secrets `TABPFN_TOKEN` and `ANTHROPIC_API_KEY`, then run **steering-loop** with
`period = 5`. It runs the command above, writes `comparison.md` to the job summary, and opens a PR whose body is
`pr.md`, `gate.md` and `comparison.md`. **steering-gate** re-checks any steering PR.

**Locally:**
```fish
uv sync
uv run python scripts/ingest_prize_eval.py    # public MOSTLY AI Prize data
mkdir -p csv; zcat csv/prize/stage1/sequential-training.csv.gz > csv/sequential-training.csv
uv tool install --exclude-newer 2026-12-08 "git+https://github.com/PriorLabs/autofit#subdirectory=plugins/autofit"
npm install -g @anthropic-ai/claude-code
.venv/bin/python scripts/day3_loop.py 5
```

To rerun one stage: `--only <stage> --force`. To reproduce the full loop above as a sandboxed simulated PR:
`.venv/bin/python scripts/simulate_pr.py 5 --autofit-iterations 30 --drift-iterations 10`.

**Cost of one period with the TabPFN engine:**
- About 6M TabPFN tokens. The free tier gives 5M a day per key.
- Claude usage for two Autofit sessions (about $0.60 each, measured) and one defender session.
- The gate runs 1 seed and caches every arm it builds (`day3/cache/`), so repeat gate runs cost nothing.

## More

- [`docs/explainer.html`](docs/explainer.html): the process and the findings above as one standalone page.
- [`docs/runs/p4-to-p5/`](docs/runs/p4-to-p5/REPRODUCE.md): the full day 4 → day 5 run (Autofit at 30 experiments,
  the defender's PR, gate, holdout comparison), every log, and the commands to reproduce it.
- [`docs/theory-expanders.md`](docs/theory-expanders.md): theory note — why prior-fitted networks fit real data; an expander sparsification lemma, its limits, and the literature.
- [`docs/notes.md`](docs/notes.md): **what we learned**, the conclusions with their evidence and the open items.
- [`docs/autofit-ideas.md`](docs/autofit-ideas.md): every idea Autofit tried, per session, and what 10 more
  experiments surfaced.
- [`docs/process.md`](docs/process.md): the full process, data splits, judges, token budget.
- [`docs/defender-mandate.md`](docs/defender-mandate.md), [`docs/defender-prompt.md`](docs/defender-prompt.md): the
  defender's rules and prompt.
- [`docs/day3-decisions.md`](docs/day3-decisions.md): every result and decision during development, with corrections.
  The logs it cites are in [`docs/training-logs/`](docs/training-logs/).
- Provenance: extracted from the development repo on 2026-12-11. `select_subset` in `resample.py` reimplements the
  post-processing of [Gandagorn/mostlyai_flat](https://github.com/Gandagorn/mostlyai_flat) (MIT). Data:
  [mostly-ai/the-prize-eval](https://github.com/mostly-ai/the-prize-eval).

## License

The code and docs in this repo are under the [MIT License](LICENSE). Third-party parts keep their own terms:

- **TabPFN-4** runs only through Prior Labs' hosted API, via `tabpfn-client` (Apache-2.0). Its use falls under
  [Prior Labs](https://priorlabs.ai)' API terms, not this license. TabPFN-4 weights are not released; earlier TabPFN
  weights (2.5 to 3.5) are under non-commercial licenses, so check the terms before any commercial or production use.
- **Autofit** ([PriorLabs/autofit](https://github.com/PriorLabs/autofit)) is installed as a tool, not included here.
- **Data** ([mostly-ai/the-prize-eval](https://github.com/mostly-ai/the-prize-eval)) is fetched at run time, not
  included here.
- `select_subset` reimplements [Gandagorn/mostlyai_flat](https://github.com/Gandagorn/mostlyai_flat) (MIT).
