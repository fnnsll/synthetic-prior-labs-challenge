# The adversarial steering process

How this repository improves a sequential synthetic-data generator, period by period, against an
adversary built on TabPFN. This is the entry point. Details live in:
- the rules for the defender: [`defender-mandate.md`](defender-mandate.md);
- the original design and the reasons for it: [`day3-design.md`](day3-design.md);
- every measured result and decision, with dates and retractions: [`day3-decisions.md`](day3-decisions.md).

## 1. The idea in one paragraph

Each period, new real data arrives. A generator produces synthetic sequences for it. An **adversary**
(Autofit: an agent that builds TabPFN-4 classifiers) tries to tell real from synthetic and reports
*what gives the synthetic data away*. A **defender** (a headless Claude Code session bound by the
mandate) turns those findings into a change to the generator. A **CI gate** accepts the change only if
it makes synthetic data harder to detect without costing privacy or accuracy. A human merge is the
approval. The next period starts from the merged generator.

```
 real data, period K ──► generator (merged steering) ──► privacy core ──► synthetic, period K
                                                                             │
           ┌──────────────── Autofit: fidelity + drift sessions ◄────────────┘
           ▼
   findings ──► defender PR (steering.toml + code + tests) ──► CI gate ──► human merge ──► period K+1
```

## 2. Data: who sees what

`csv/sequential-training.csv`: 20,000 groups (sequences of 5 to 10 rows, 10 columns: categorical
`alice`, `emily`, `john`; numeric `david`, `jacob`, `james`, `lucas`, `mary`, `mike`, `sarah`). Groups are
shuffled with a fixed seed and cut into **5 periods of 4,000**. Each period is split 50/50 into train and
holdout.

| set | contents | used by |
|---|---|---|
| period-K **holdout** (`day3/hold_K*`, 2,000 groups) | real groups of period K never trained on | the `compare` stage and the Autofit fidelity table. **The defender never opens it.** |
| **train** of periods 1..K | the generator's data | the period run (`prep`) |
| train-only **fit / val** halves of periods 1..K (`train_split(K)`, seed 123) | val = a stand-in holdout made from training data | defender diagnostics and the CI gate |
| inside fit: **generator fit / internal reference** (50/50, seed 321) | the generator learns from the first; the privacy core uses the second as its yardstick | `prep.synth` |

Rule: anything that changes the generator is decided on training data only. The holdout only scores.

## 3. The parts

### Generators (`[generator]` in `steering.toml` picks one)

| engine | what it is | where |
|---|---|---|
| `tree` (default) | autoregressive CART chain. Each column of row t is a decision tree over row t−1 (plus steering inputs). A synthetic value is a real training value drawn from the leaf. | `src/nogan_synth/sequential.py` |
| `tabpfn` | one TabPFN classifier per column over its observed values ("missing" is its own class). Inputs: raw values at lags 1–3, step index, columns already drawn in this row, and (with `length_feature`) the group's length. Every value is drawn from TabPFN's predicted probabilities. | `src/nogan_synth/tabpfn_seq.py` |

Both engines can take `length_feature = true`: the group length is drawn first, from real lengths, and every draw is
conditioned on it. Why: length predicts content from step 0 in this data. For `james`, `emily` and `lucas`, long and
short groups differ by TVD 0.61–0.72, against about 0.05 for a random split.

### Privacy core (always on, `scripts/day3_prep.py::synth`)

The generator writes 8× more groups than needed. `select_dcr_balanced` then keeps groups that are no
closer to the generator's fit data than real data from the internal reference is. It scores with MOSTLY AI's own
embeddings and keeps the worst subset of columns under the target. Then `select_subset_sequential`
matches low-order statistics. Privacy gate (inferred from the MOSTLY AI Prize's `is_qualified` flags; the
prize does not publish one): **dcr_share ≤ 0.519 and nndr_ratio ≥ 0.54**.

### Judges

| judge | sees | cost |
|---|---|---|
| local judge | HistGB on the wide table (one row per group) plus every `[[referee]]` feature | local |
| TabPFN judge | the same table, TabPFN 8-fold CV | ~0.1M tokens per arm |
| MOSTLY AI report | accuracy (single columns, pairs, sequence coherence), its own discriminator, privacy distances; the prize leaderboard metric | local |

`[[referee]]` features are frozen statistics from earlier findings (autocorrelations, co-movement, residual
persistence, category effects). Once a finding is answered, every later judge keeps scoring it.

### Adversary (Autofit)

Two sessions per period, each 10 iterations, target `label`, metric ROC AUC, with a neutral context
(`scripts/autofit_context.txt`):
- **fidelity**: real period-K holdout vs synthetic. What gives the synthetic data away.
- **drift**: period K vs period K−1, real vs real. A finding that also wins here is drift, not a synthesis
  error.

### Defender

A headless Claude Code session (`docs/defender-prompt.md`) that follows `docs/defender-mandate.md`. It may only
change the paths `scripts/steering_guard.py` allows. It diagnoses on training data only
(`scripts/steering_diagnose.py`), makes the weakest sufficient change, adds tests, runs the gate, and writes the PR
body.

### Levers (`steering.toml`)

| section | changes | engine |
|---|---|---|
| `[[history]]` | extra inputs to the transition tree (lag-k, running mean, delta, …) | tree |
| `[[target]]` | what the tree predicts (`step_change`, optionally against a partner column) | tree |
| `[[referee]]` | frozen statistics every judge scores; add one per finding answered | both |
| `[generator]` | the engine and its options: `length_feature`; for TabPFN also `late_weight`, `prior_match`, `softmax_temperature` | both |

### CI gate (`scripts/steering_validate.py`, also `.github/workflows/steering.yml`)

Control arm = the merged steering (`--base`); steered arm = the PR. Both go through the same privacy core on the
train-only split, 3 synth seeds. The PR passes only if **all** of these hold:
1. steered privacy pass rate ≥ 2/3;
2. local judge AUC falls (control − steered > 0);
3. TabPFN judge AUC falls (`--tabpfn`, first seed);
4. MOSTLY AI accuracy falls by at most 0.005. Added 2026-12-11: without it, the judges alone passed changes that cost
   0.13 and 0.014 accuracy.

The summary also gives a per-finding table: each referee statistic's real-vs-synthetic AUC against the real-vs-real
floor.

## 4. Running a period

Setup (once):
```fish
uv tool install --exclude-newer 2026-12-08 "git+https://github.com/PriorLabs/autofit#subdirectory=plugins/autofit"
autofit doctor
set -Ux TABPFN_TOKEN_2 <key>          # fish universal variables, never written into the repo
set -x TABPFN_TOKEN $TABPFN_TOKEN_2   # the key every script and Autofit uses
set -x ANTHROPIC_API_KEY <key>        # Claude for both agents (Autofit, defender); or pass --claude-login
```

One period, one command, resumable (`day3/loop/pK/state.json`); `--only <stage> --force` reruns a stage:
```fish
.venv/bin/python scripts/day3_loop.py K
```

| stage | does | output in `day3/loop/pK/` |
|---|---|---|
| prep | copies the merged `steering.toml` to `base_steering.toml`; builds the bare arm (tree, no steering) and the merged arm for period K | `bare/`, `merged/`, `base_steering.toml` |
| adversary | Autofit fidelity and drift sessions; waits for both; keeps their scores | `autofit-report-*.html`, `state.json` |
| defend | headless defender: diagnosis on training data, change, tests, gate draft, PR body | changed files, `pr.md` |
| gate | the CI gate: defender's `steering.toml` vs `base_steering.toml`, 1 seed by default | `gate.md` |
| compare | builds the PR's arm like the others; bare / merged / PR on the real holdout (local judge, TabPFN judge, MOSTLY AI accuracy and privacy) | `pr/`, `compare.csv`, `comparison.md` |

The holdout is scored only in `compare`, after the defender has finished, so nothing the defender sees depends on it.
A human then reviews `pr.md`, `gate.md` and `comparison.md` and merges, or not. The `steering-loop` workflow opens the
PR. During development every PR was simulated (`docs/demo-prs/`).

## 5. Token budget (TabPFN API, per key: 5M a day, 20M a month; two keys)

| step | tokens |
|---|---|
| TabPFN-engine generation, one arm, one seed (pool 8×, ~100 predict calls at ~12k each) | ~1.2M (measured) |
| TabPFN judge, one arm | ~0.1M (measured) |
| Autofit, both sessions | ~2M (estimate; not metered per session) |
| prep with TabPFN as the merged engine (steered arm) | ~1.2M (estimate) |
| gate, tree vs tree | ~0.2M (judge only, measured) |
| gate, TabPFN base vs TabPFN PR, 1 seed | ~2.6M (estimate: 2 arms × 1.2M + judges) |

The gate caches every arm it generates (`day3/cache/`, keyed by steering file, generator code, period, seed), so the
defender's draft gate and the gate stage pay for each arm once. A TabPFN-based period is about **6M tokens**: prep 1.2M, Autofit 2M, judge 0.3M, gate with 1 seed 2.6M. That
needs both keys or two days. Switch keys between stages:
`set -x TABPFN_TOKEN $TABPFN_TOKEN` or `set -x TABPFN_TOKEN $TABPFN_TOKEN_2`.

## 6. Safety rules

- The defender never reads `day3/hold_*` or tables built from them. `steering_guard.py` scans the steering code for
  holdout paths.
- API keys live only in fish universal variables. Never in files, logs or commits.
- The TabPFN API is acceptable for this public dataset. Private data must use a local TabPFN.
- Nothing is committed, pushed or opened as a PR unless `--open-pr` is given.

## 7. Where things stand (2026-12-11)

| step | result (measured) |
|---|---|
| period 3 PR (tree, lag-2/3 step inputs) | gate pass; local judge 0.939 → 0.927 |
| period 4 PR (tree, co-movement targets) | first rejected: missing values propagated, accuracy 0.905 → 0.775. Fixed, then passed locally: 0.937 → 0.932, accuracy −0.004. TabPFN judge step outstanding |
| TabPFN engine, all 10 columns, seed 42 | beats the tree on both judges (local 0.937 → 0.854, TabPFN 0.997 → 0.961); loses accuracy 0.905 → 0.891 and MOSTLY AI discriminator 0.692 → 0.733 |
| cause of TabPFN's accuracy loss | generation blind to group length; random-forest stand-in, steps 5–7 TVD 0.09 → 0.056 (floor 0.054) |
| tree + `length_feature` | gate pass, 3 seeds: local judge 0.929 → 0.919, **accuracy 0.907 → 0.912** |
| TabPFN + `length_feature` | gate pass, seed 42 only: local judge 0.935 → **0.759**, TabPFN judge 0.997 → **0.832**, accuracy 0.906 → **0.918**, privacy pass. Base engine for day 5 |
| day 5, TabPFN base vs real period-5 holdout | local judge 0.680 (tree bare 0.952), TabPFN judge 0.784 (0.9996), accuracy 0.906 (0.890), privacy 2/2 (1/2); Autofit fidelity baseline 0.786 (day 4: 0.990), best finding per-position step changes (+0.005); no drift |
| leaderboard (rough, not like-for-like) | prize stage-1 sequential, 28 qualified entrants: our accuracy relative to the real-vs-real ceiling would rank about 22nd of 29 |

Open items: the TabPFN judge step on the tree-length and period-4 PRs; `_initial_frame` uses `.first()`, which skips
missing values (small, pre-existing); `scripts/day3_qa_fast.py` disagrees with the full report (deletion
undecided); the GitHub secret `TABPFN_TOKEN` is not yet added; nothing is committed.
