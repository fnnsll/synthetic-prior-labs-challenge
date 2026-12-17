# Day 3 decision log — one entry per period

Each period records: data, synthesizer config, which decisions were taken (and by whom), the measured
results, and what the findings imply. Design: `docs/day3-design.md`. Raw notes: `docs/day3-autofit-theory.md`.
Order: shuffled (ORDER_SEED 0); period = 4,000 groups, 50/50 train/hold (SPLIT_SEED 1).

---

## Period 1

**Data:** train_1 (2,000 groups) · hold_1 (2,000) · null table hold_1 vs train_1.
**Synthesizer:** `SequentialAutoregressiveSynthesizer`, tree, msl 9 (= 6e-4 × train rows), no history features.
**Decisions:**
- D1.1 (user) Autofit gets a neutral label (`label`) and identical context for fidelity and null tables, so the
  null session searches as hard → fair noise floor.
- D1.2 (user) no steering applied in period 1 (baseline).

**Results**
| check | fidelity (hold vs synth) | null / drift |
|---|---|---|
| local proxy (HistGB) | 0.955 | 0.503 |
| referee (TabPFN) | 0.9993 | 0.5092 |
| Autofit | 0.9994 (ens 0.9996), session 3caf0f | 0.5167 = baseline, session fd82c1 |
| QA overall accuracy | 0.8975 (single seed) / 0.8972 (3-seed mean) | — |
| QA privacy | dcr_share 0.525 ✅; nndr 0.756 (seed 42), 0.79/0.87/0.84 (3 seeds) | — |

**Findings (Autofit 3caf0f):** residual persistence lucas/james (0.884/0.787), james–lucas co-movement (0.810),
2–3-step oscillation in synthetic (james/david acf2–3, 0.66–0.79), more missing sarah in synthetic (0.631).
Diagnosis: lag-1 chain lacks persistent group state.

**Follow-up taken outside the period run (debug only, on hold_1):** steering mechanism built
(`nogan_synth.steer`, `steering.toml`); local trial: small fidelity gain (≤0.02 proxy) at a privacy cost;
no stable steered core yet (nndr too noisy from one synthetic sample). Not applied to period 2.

---

## Period 2

**Data:** train_1..2 (4,000 groups) · hold_2 (2,000) · drift table hold_2 vs hold_1.
**Synthesizer:** same as period 1 — tree, msl 19 (scaled to train rows), **no history features**.
**Decisions:**
- D2.1 (user) treat period 2 exactly as period 1: control only, no steering and no sweep changes applied.
- D2.2 (carried) same neutral Autofit label/context as period 1.
- D2.3 (carried) QA reported as a 3-qa-seed mean (from the period-1 noise finding).

**Results**
| check | fidelity (hold vs synth) | drift (hold_2 vs hold_1) |
|---|---|---|
| local proxy (HistGB) | 0.949 | 0.477 |
| referee (TabPFN) | 0.9990 | 0.4862 |
| Autofit | 0.9993 (ens 0.9993, baseline 0.9992), session 75e491 | best 0.5146 (baseline 0.4889), all runs 0.483–0.515, session fd2a1d |
| QA overall accuracy (3-seed mean) | 0.9023 (uni 0.971, biv 0.913, tri 0.792, coh 0.934) | — |
| QA privacy (3-seed) | dcr_share 0.535 ❌ (above 0.53); nndr 1.25/0.61/1.00 | — |

**Reading so far:** doubling training data moved fidelity barely (proxy 0.955→0.949, referee 0.9993→0.9990,
accuracy 0.897→0.902) — consistent with the flat learning curve. Drift ≈ chance, as expected for shuffled order.
Privacy is now marginally *outside* (dcr_share 0.535): with msl scaled to rows, the period-2 synth sits
slightly closer to training than to holdout.

**Findings (Autofit 75e491, descriptive single-feature AUCs):** `james__acf2` 0.71, `david__acf2` 0.67,
within-group `david_james__corr` 0.63, `jacob__absdiff2/3` ≈ 0.60, then james–mary/mike correlations and
`sarah__const_frac`. No single feature separates; the 0.999 comes from combining many. Dropping raw position
columns costs 0.0005; top-120 feature selection costs 0.0017. Categorical transition counts, lead–lag links
and end-of-sequence values added nothing.

**Drift (fd2a1d):** nothing separates hold_2 from hold_1 (0.483–0.515) — as expected for shuffled order.
Autofit's noise floor ≈ 0.51–0.52, matching period 1's null (0.517).

**Across periods 1→2 (stable vs agent-dependent):**
- Stable giveaways, found independently both times: 2-step autocorrelation in james (0.709 → 0.71) and david
  (0.664 → 0.67); james-linked co-movement (james–lucas 0.81 in P1; david–james 0.63 in P2). These are the
  robust steering targets.
- Agent-dependent: P1's top feature (residual persistence, `lucas__jres_acf1` 0.884) was not built in P2 —
  the agent explores differently each session, so a finding's absence is not evidence it was fixed.
  Implication for the loop: carry earlier findings forward in the referee's frozen features, so "fixed"
  is judged by the same features, not by the agent happening to rebuild them.
- More data (2k → 4k groups) did not change the picture: referee 0.9993 → 0.9990, accuracy 0.897 → 0.902.

---

## Core calibration (between periods 2 and 3) — local, on spent periods 1–2

**Leaf size (MSL_FRAC) — measured,** 3 synth seeds × 2 qa seeds per setting (`day3/calibrate_core.csv`):
| period | frac | msl | proxy AUC | accuracy | dcr_share mean (max) | nndr median | privacy pass rate |
|---|---|---|---|---|---|---|---|
| 1 | 6e-4 | 9 | 0.952 | 0.898 | 0.522 (0.526) | 0.83 | 0.50 |
| 1 | 9e-4 | 14 | 0.958 | 0.896 | 0.523 (0.528) | 1.03 | 0.33 |
| 1 | 1.2e-3 | 19 | 0.964 | 0.897 | 0.517 (0.523) | 0.91 | 0.67 |
| 1 | 1.8e-3 | 28 | 0.971 | 0.894 | 0.517 (0.522) | 0.86 | 0.67 |
| 2 | 6e-4 | 19 | 0.950 | 0.903 | 0.528 (0.536) | 0.93 | 0.33 |
| 2 | 9e-4 | 28 | 0.959 | 0.901 | 0.531 (0.534) | 0.80 | 0.50 |
| 2 | 1.2e-3 | 37 | 0.964 | 0.901 | 0.527 (0.531) | 1.06 | 0.33 |
| 2 | 1.8e-3 | 56 | 0.974 | 0.898 | 0.529 (0.531) | 1.07 | 0.33 |
Reading: leaf size is not a privacy lever here. Period 2's dcr_share sits at the 0.53 ceiling at every size
(0.527–0.531); pass rate never exceeds 0.67; fidelity degrades steadily with larger leaves (0.950 → 0.974).
- **D-C.1 (user):** use post-processing (oversized pool + `select_subset_sequential` with a separation term,
  optional exact-copy dedup) as the core privacy lever; keep MSL_FRAC = 6e-4 (best fidelity). Variant pending
  the post-processing sweep (`day3/calibrate_post.csv`).

**Post-processing sweep — measured** (msl frac 6e-4; pool ×4; 3 synth × 2 qa seeds; `day3/calibrate_post.csv`):
| period | variant | proxy AUC | accuracy | dcr_share mean (min) | nndr min | pass (corrected gate) |
|---|---|---|---|---|---|---|
| 1 | none | 0.952 | 0.899 | 0.522 (0.518) | 0.37 | 1/6 |
| 1 | select | 0.938 | 0.905 | 0.525 (0.519) | 0.05 | 1/6 |
| 1 | select + sep 0.3 | 0.941 | 0.900 | 0.520 (0.517) | 0.22 | 1/6 |
| 1 | dedup + select + sep 0.3 | 0.945 | 0.901 | 0.522 (0.519) | 0.24 | 1/6 |
| 2 | none | 0.951 | 0.902 | 0.527 (0.522) | 0.87 | 0/6 |
| 2 | select | 0.945 | 0.901 | 0.531 (0.528) | 0.82 | 0/6 |
| 2 | select + sep 0.3 | 0.949 | 0.884 | 0.532 (0.527) | 0.67 | 0/6 |
| 2 | dedup + select + sep 0.3 | 0.947 | 0.888 | 0.538 (0.531) | 0.62 | 0/6 |
Selection helps fidelity/accuracy a little; no variant brings dcr_share down; group-summary separation does
not act on the row-level distances qa measures.

**Correction — privacy gate (retracts the 0.50–0.53 / 0.77–1.12 ranges used above):** neither the prize's
stage2-evaluation.py nor mostlyai-qa defines a threshold. Inferred from the prize's own `is_qualified` flags
(stage1-results.csv, 540 results): **dcr_share ≤ 0.519** (unqualified from 0.520), **nndr_ratio ≥ ~0.54**
(sequential), no upper nndr bound. Under it, period 2 passes **0/6 at every leaf size and every post-processing
variant**; period 1 passes only at msl frac ≥ 1.2e-3 (5/6). dcr_share is the binding constraint, nndr mostly fine.
Gate constants updated in `scripts/day3_calibrate_core.py` (used by `steering_validate.py`).

**Internal-reference selection (`select_dcr_balanced`) — measured** (fit on half of train, other half = internal
reference; row-level, qa's own embeddings and 7 column subsets, worst-subset scoring; msl from full train;
2 synth × 2 qa seeds; `day3/calibrate_refbal.csv`; gate dcr_share ≤ 0.519, nndr ≥ 0.54):
| period | variant | proxy AUC | accuracy | dcr_share mean (max) | nndr min | pass |
|---|---|---|---|---|---|---|
| 1 | none | 0.953 | 0.898 | 0.524 (0.526) | 0.35 | 0/4 |
| 1 | pool ×4, target 0.49 | 0.968 | 0.880 | 0.516 (0.528) | 0.24 | 2/4 |
| 1 | pool ×8, target 0.49 | 0.966 | 0.881 | 0.516 (0.525) | 0.29 | 3/4 |
| 1 | pool ×8, target 0.45 | 0.967 | 0.881 | **0.510 (0.513)** | 0.68 | **4/4** |
| 2 | none | 0.949 | 0.901 | 0.527 (0.530) | 0.51 | 0/4 |
| 2 | pool ×4, target 0.49 | 0.956 | 0.903 | 0.512 (0.516) | 0.66 | **4/4** |
| 2 | pool ×8, target 0.49 | 0.955 | 0.902 | 0.514 (0.517) | 0.29 | 3/4 |
| 2 | pool ×8, target 0.45 | 0.961 | 0.901 | **0.511 (0.515)** | 0.53 | 2/4 |
First lever that moves dcr_share under the gate in both periods. Cost: fidelity (proxy +0.007 to +0.015) and,
at period 1 only (1k-group fit set), accuracy 0.898 → 0.881; at period 2 accuracy unchanged. Remaining
failures are mostly nndr on single runs (noisy 10th-percentile statistic).
- **D-C.2 (user):** core default = internal-reference selection, pool ×8, target_share 0.45, ref_frac 0.5,
  MSL_FRAC 6e-4 of full train (`POST` in `scripts/day3_prep.py`). CI (`steering_validate.py`) now builds both
  arms through the same `prep.synth`, so it judges the production core.

**First CI gate run (local) on the stable 5-feature `steering.toml` — measured** (periods 1–2 train-only:
fit 2k / val 2k groups; production core; 3 synth seeds; `day3/steering_validate.log`):
| arm | proxy AUC (sd) | accuracy | dcr_share | nndr median | privacy pass |
|---|---|---|---|---|---|
| control | 0.9695 (0.0048) | 0.8838 | 0.505 | 0.79 | 2/3 |
| steered | 0.9708 (0.0019) | 0.8839 | 0.510 | 0.60 | 2/3 |
Gate: privacy ✅ (2/3 ≥ 2/3); fidelity ❌ (gain −0.0012, inside the seed noise). **CI rejects the change.**
Caveat on the judge: the local proxy sees only the baseline wide features (positions + 32 aggregates), not the
statistics the steering targets (2-step autocorrelation, within-group co-movement), so it may not register the
targeted improvement either way.

**CI gate rerun with referee-feature judge (11 frozen findings) — measured** (`day3/steering_validate_ref.log`):
| arm | proxy AUC (sd) | accuracy | dcr_share | nndr | privacy pass |
|---|---|---|---|---|---|
| control | 0.9925 (0.0007) | 0.8825 | 0.512 | 1.03 | 2/3 |
| steered | 0.9945 (0.0001) | 0.8828 | 0.509 | 1.41 | 2/3 |
Judge sharper: control 0.9695 → 0.9925 (referee features carry real signal). Steered still **worse**, gap 0.0020 ≈ 3× control sd
→ the 5 stable history features do not close the giveaways; they slightly widen them. **CI rejects; steering.toml [[history]]
should not merge as-is.** Referee entries stay (judge only).

**Per-finding breakdown — measured** (`day3/steering_validate_feat.log`, `day3/steering_summary.features.csv`;
univariate real-vs-synthetic AUC per frozen finding, 3 seeds; floor = real vs real ≤ 0.52):
| finding | real mean | control mean | steered mean | control AUC | steered AUC |
|---|---|---|---|---|---|
| james acf3 | −0.57 | −0.04 | −0.12 | 0.768 | 0.721 |
| james acf2 | −0.28 | +0.06 | +0.05 | 0.700 | 0.683 |
| david acf3 | −0.48 | −0.09 | −0.19 | 0.703 | 0.657 |
| david acf2 | −0.26 | 0.00 | −0.04 | 0.666 | 0.636 |
| james–lucas step co-movement | 0.94 | 0.67 | 0.64 | 0.874 | 0.889 |
| lucas residual persistence | 0.97 | 0.78 | 0.80 | 0.936 | 0.939 |
| james residual persistence | 0.94 | 0.73 | 0.74 | 0.855 | 0.860 |
| david–james level corr | −0.70 | −0.55 | −0.56 | 0.678 | 0.676 |
| sarah const share / missing | 0.68 / 1.17 | 0.59 / 1.22 | 0.56 / 1.26 | 0.607 / 0.662 | 0.624 / 0.680 |
| jacob 2-step change | 3.54 | 3.17 | 3.37 | 0.511 | 0.506 |
Reading: steering moves exactly what it targets (james/david acf2–3 AUC down 0.02–0.05, means toward real) but only
~15–25% of the gap; the strongest giveaways are cross-column (james–lucas co-movement, residual persistence), which
lag/delta inputs leave untouched or slightly worse. Overall AUC is dominated by those, so the gate sees no gain.
Conjecture: a per-column CART step with lagged inputs cannot reproduce joint (james, lucas) dynamics; the fix is a
mechanism change (e.g. generate the james/lucas residual jointly), not more history inputs.

**Determinism bug (fixed):** mostlyai.qa's column splitter uses the global `np.random`, so `select_dcr_balanced` varied
between runs (control AUC 0.9925 vs 0.9939 across two gate runs with identical seeds). Now seeded locally from
`random_state` and the caller's state is restored; `tests/test_select_dcr_balanced.py`. The two gate runs' gaps
(−0.0020, −0.0004) are therefore noise-level; conclusion "no gain" stands.

**Mechanism lever added: `[[target]]` (`nogan_synth.steer.target_transforms.StepChange`).** The transition tree
predicts `col_t − col_{t−1} − β·(partner_t − partner_{t−1})` and the level is rebuilt (value grid, clipped to the
training range). Candidate entries: james, lucas|james, david|james. Tests: exact round trip, partner ordering,
persistence closer to real than level targets on a random-walk fixture (32 pass). Not yet gated.

**Could we have known in advance? — measured: yes.** Real-data-only audit (2 s, no synthesis): within-group ICC
james 0.91, mike 0.88, lucas 0.69; step co-movement david–james −0.80, james–lucas 0.66, jacob–mary 0.64,
david–lucas −0.54. Autofit found the james/lucas/david structure on day 1 (P1); our P1 mapping chose *inputs*
(history) over *targets* — a mechanism choice, not missing information. mike and jacob–mary appear in the
audit but have not been flagged by the adversary yet. Proposal: run this audit at period 0 and put its
`[[target]]` entries into the core, so the adversary only has to find what the audit misses.

**CI gate with `[[target]]` (history + targets) — measured, PASS** (`day3/steering_validate_target.log`):
| arm | proxy AUC (sd) | accuracy | dcr_share | nndr | privacy pass |
|---|---|---|---|---|---|
| control | 0.9929 (0.0006) | 0.8844 | 0.507 | 0.83 | 2/3 |
| steered | **0.9488** (0.0033) | 0.8815 | 0.507 | 1.18 | **3/3** |
Per finding (control → steered AUC; floor ≤ 0.52): lucas residual persistence 0.935 → 0.524, james residual persistence
0.854 → 0.507, james–lucas co-movement 0.873 → 0.519, david–james corr 0.676 → 0.515 — all four at the real-vs-real floor.
james/david acf2–3 only 0.04–0.07 better (still 0.62–0.70); sarah findings unchanged (untargeted). Accuracy −0.003.
Gain +0.044 ≈ 13× steered sd. First steering change the gate accepts. Remaining giveaways: lag-2/3 autocorrelation
of james/david (negative in real data: mean-reversion over 2–3 steps that a lag-1 step model does not produce), sarah.

**Attribution: targets only — measured, PASS** (`day3/steering_validate_targets_only.log`): control 0.9932 → steered
0.9519 (gain +0.041; combined history+targets +0.044). Targets alone fix co-movement/residual findings (james–lucas
dcorr 0.516, james resacf 0.504, lucas resacf 0.576, david–james corr 0.560) but leave james/david acf2–3 untouched
(gain ≤ 0.007). History alone moved acf2–3 by 0.02–0.05 and nothing else; combined moved acf2–3 by 0.04–0.07 and
gave the best residual numbers. **The levers are complementary → keep both** (`steering.toml` as is).

## Period 3 (loop run, 2026-12-10)

**Arms on the real period-3 holdout — measured** (train periods 1–3 = 6k groups, holdout 2k; merged steering =
history + targets; `day3/p3_eval.log`; one synth seed, qa seeds 42/1):
| arm | judge AUC base / + referee | accuracy | dcr_share | nndr | privacy |
|---|---|---|---|---|---|
| control | 0.956 / 0.990 | 0.893 | 0.507–0.512 | 1.00–2.86 | 2/2 |
| steered | **0.902 / 0.915** | 0.885 | 0.506–0.507 | 1.04–1.30 | 2/2 |
First out-of-sample confirmation: the steering merged on periods 1–2 train data holds on a new period's holdout.

**Adversary:** Autofit 5b8f10 on the steered table (key 2). Baseline 0.9937 (P1 fidelity baseline was 0.9994).
Context string differs from P1/P2 (originals not recoverable): it names within-sequence dynamics, which nudges the
adversary toward the giveaways being fixed → P3 adversary numbers are not strictly comparable to P1/P2.

**Defender diagnosis (real vs steered, holdout 3):** step autocorrelation of james/david at lags 1–4:
real james 0.13 / −0.30 / −0.52 / −0.27, steered 0.17 / −0.14 / −0.16 / −0.12 (david similar). Real steps reverse
the step taken 2–3 steps earlier; the step-target tree only sees the last step.

**Simulated defender PR (uncommitted):** `delta` history template gains `k` (change k steps back; k=1 unchanged);
`[[history]]` delta k=2,3 for james and david; referee `acf` gains `step=true`, frozen james/david lag-3 step acf;
`[meta] period = 3`. Tests: delta k known values, k=3 no-look-ahead, step-acf known values (35 pass).

**CI change (infra, not defender):** `steering_validate.py --base` — the control arm uses the merged branch's
steering, so a PR must beat what is merged, not the unsteered core. Workflow fetches the base `steering.toml`.

**Adversary result (5b8f10, measured):** baseline 0.9937 → best 0.9950 (008: lag-2 cross-correlations of numeric
pairs, lag-2/3 autocorrelation, lag-1 autocorrelation of first differences); ensemble 0.9954. 009
(categorical-switch × numeric co-movement) not better than 008. The engineered features add only +0.0017: most of
the separation is already in the raw wide table. Findings agree with the defender's own diagnosis (step reversal).

**Fixed TabPFN referee, period 3 (measured, key 2):** control 0.9997 → steered 0.9934. 1 − AUC rises 22×
(0.0003 → 0.0066), but the strong judge still separates almost perfectly; the local HistGB judge (0.902) is far
weaker than TabPFN on this table. The CI judge is the weak one — a PR can pass CI and barely move TabPFN.

**Simulated PR CI result — measured, PASS** (`day3/steering_validate_p3.log`, body `day3/pr_p3.md`): merged 0.9388 →
PR 0.9269 (+0.0118 ≈ 4× sd), privacy 3/3, accuracy +0.002. Step-reversal findings to the floor (james 0.632 → 0.514,
david 0.578 → 0.507). Regression: david–james corr 0.521 → 0.555.

**Per-block diagnostic, P3 steered (measured, `day3/blocks_p3_steer.csv`):** each column block alone, TabPFN vs HistGB:
lucas 0.839/0.785, james 0.829/0.750, mike 0.803/0.710, sarah 0.776/0.759, david 0.769/0.722, mary 0.672/0.640,
john 0.657/0.566, alice 0.639/0.560, jacob 0.592/0.582, emily 0.585/0.567. TabPFN beats HistGB in every block, most on
mike and the categoricals. mike was never flagged by Autofit (it reports experiments, not per-feature importances).

**CI: TabPFN referee step added** (`steering_validate.py --tabpfn`, first synth seed, ~100k tokens/arm; workflow uses
repo secret TABPFN_TOKEN; user approved the API for CI). tabpfn-client 0.11.5 installed into .venv via uv (no core
dependency changes).

**Per-column coverage (user request) — built:**
- `steering_validate.py` now reports, for every source column, the AUC of that column's block alone (HistGB both
  arms; TabPFN for the steered arm with `--tabpfn`) on the train-only split, and whether any steering entry names
  the column (`covered`). Also written to `<summary>.columns.csv`. Smoke-tested on a 400-group slice; full gate not rerun.
- `scripts/autofit_context.txt`: the Autofit context now lives in the repo (P1/P2 wording was not recoverable) and asks
  for a per-source-column ablation and feature importances.
- Mandate rules 6–7: every column above ~0.6 is answered or listed as uncovered; defender diagnostics run on the
  train-only split only.

**Retraction — process violation in period 3:** the defender diagnosis (step autocorrelations) and the per-block
diagnostic used `day3/hold_3` / `disc_control_3_steer.csv`, which the mandate forbids the defender. The holdout
evaluation itself (p3_eval, referee) is allowed — it is the judging step, not the defender. The PR's evidence must be
redone on the train-only split before it counts; the CI result (train-only) stands.
- **D3.x (user):** per-column checks only when Autofit's findings point at columns; no forced per-column step and
  no ablation request in the context. → `--per-column` is opt-in, mandate rule "every column is looked at" removed,
  `scripts/autofit_context.txt` neutral (stored for reproducibility; same text for fidelity and null/drift).
  Open question, measurable next period: does Autofit ablate columns on its own? In 5b8f10 it did not (mike 0.80 alone,
  unmentioned); report `drop`/importance behaviour each period.

**PR evidence redone on the train-only split (measured, `day3/pr_p3_diag_trainonly.log`):** step acf lags 1–4, james:
real 0.19/−0.35/−0.57/−0.31; bare −0.10/−0.04/−0.05/−0.03; merged 0.17/−0.11/−0.16/−0.13; PR 0.15/−0.29/−0.46/−0.08
(david same pattern). Confirms the holdout-based finding without touching holdouts; PR closes most of lags 2–3,
worsens lag 4. `scripts/steering_diagnose.py` added (train-only, reuses `steering_validate.train_split`).

## Period 4 test (2026-12-10): bare vs day-3 baseline vs current (PR treated as merged)

Real period-4 holdout (2k groups), train periods 1–4 (8k), one synth seed, qa seeds 42/1, judge = current referee
features; TabPFN API (key 2). `day3/p4_eval.csv`, `scripts/day3_period_eval.py`.
| arm | local AUC base / + referee | TabPFN | accuracy | dcr_share | nndr (min) | privacy |
|---|---|---|---|---|---|---|
| bare | 0.951 / 0.991 | 0.9994 | 0.897 | 0.506 | 0.70 | 2/2 |
| day-3 baseline | 0.880 / 0.896 | 0.9907 | 0.887 | 0.510 | 0.53 | 1/2 |
| current (+ P3 PR) | **0.854 / 0.870** | **0.9897** | 0.887 | 0.506 | 0.51 | 1/2 |
Reading: on unseen data the PR improves on the day-3 baseline for both judges (local −0.026, TabPFN −0.001), and
steering overall cuts TabPFN 1−AUC from 0.0006 to 0.0103 (17×). Cost vs bare: accuracy −0.010. Privacy: dcr_share fine
in every run; both steered arms miss once on nndr (0.527, 0.512) just under the inferred floor 0.54 — that floor is only
bounded to 0.44–0.537 by the prize data, so these are uncertain, not clear failures. Single synth seed: TabPFN gap
0.001 between day-3 and current is within plausible seed noise (unmeasured).

**Period-4 Autofit (measured, key 2, neutral context from `scripts/autofit_context.txt`):**
- Fidelity 03de87 (real hold 4 vs current arm): baseline 0.9901 → best 0.9933 (`010_cat_num_eta`), ensemble 0.9942.
  Gains stack in order: within-sequence Pearson corr of all 21 numeric pairs (+0.0009 over shape features),
  corr of first differences for all pairs (+0.0007), lag-1 cross-correlation both ways + lag-1 acf (+0.0003),
  within-sequence eta² of each numeric explained by each categorical level (+0.0002). Report narrative was template
  text only (no agent prose); no per-column ablation or importances.
- Drift/null a4e975 (real hold 4 vs real hold 3): baseline 0.5248, nothing better, ensemble 0.5258 → no detectable
  drift; every fidelity finding counts as synthesis error (mandate rule 2).
- Not named by Autofit: lag-4 step reversal, mike alone (mike enters only through the all-pairs correlations).

**Period-4 defender PR (simulated, uncommitted; base = `day3/steering_base_p3.toml` = steering after the P3 PR):**
- Diagnosis, train-only (period 4, fit 4k / val 4k; `day3/diag_p4.log`, `day3/diag_pairs_steering_p4.csv`): top
  statistics by own AUC — step corr james–mike 0.607 (real −0.24 / current −0.08), lucas–mike 0.603, cat eta
  lucas|john 0.589 (synth *higher*: 0.56 vs 0.46), corr james–mary 0.580, mike|john eta 0.572, ...; jacob–mary step
  corr real 0.62 vs 0.35. Lag-4 step acf real −0.31 vs −0.07.
- Change: `[[target]]` step_change mike|james, mary|jacob; `[[history]]` delta k=4 james, david; `[[referee]]` 6 new
  frozen findings incl. new template `cat_eta` (+ known-value test); `[meta] period = 4`. `steering_diagnose.py --pairs`.
- Uncovered: categorical→numeric dependence too strong in synth (lucas|john, mike|john); no template — judge only.

## TabPFN as generator (2026-12-10)

**Checks (measured via the API's own settings/quotes, tabpfn-client 0.11.5):** V4 limits — max_classes 160,
train rows 10M, test rows 1M (300k with full regression output). `TabPFNRegressor.predict(output_type="full")` works
through the API: logits over 4,992 bins + borders → a sampleable predictive distribution (no class trick needed).
`estimate_cost` (shapes only): ~12k tokens per predict call (10k cache_predict), **flat** in train rows (3.7k–30k)
and test rows (2k–32k) → cost = number of calls (columns × steps), ~1.2M tokens for a full 10-column generator.
Daily limit 5M per key; both keys near today's limit → trial limited to 2 TabPFN columns (18 calls).

**Built:** `SequentialAutoregressiveSynthesizer(tabpfn_cols=...)` — hybrid: those columns are drawn first at each step
from TabPFN's full predictive distribution (bin by probability, uniform within), conditioned on context + earlier
TabPFN columns; the tree generates the rest given them; target transforms rebuild levels as before. `_draw_full` +
offline tests with a stand-in regressor (`tests/test_tabpfn_hybrid.py`; 36 pass). `scripts/tabpfn_hybrid_trial.py`.

**Period-4 PR, first CI run — measured, REJECTED** (`day3/steering_validate_p4.log`): local AUC merged 0.9380 →
PR 0.9979, TabPFN 0.9970 → 0.9999, accuracy 0.905 → 0.775; privacy 3/3. Targeted findings did improve (james–mike
step corr 0.609 → 0.526, jacob–mary 0.550 → 0.502, lag-4 step acf 0.580 → 0.530). First PR the gate stopped.
Root cause (measured): step targets propagated missing values — `jacob` is 80% missing, so mary|jacob targets were
mostly missing and a missing level stayed missing for the rest of the group (mary 70% of the value distribution
changed; john shifted as a knock-on; univariate accuracy 0.974 → 0.893 before any post-processing).
Fix (mechanism, in the PR): missing previous level → the tree predicts the level (restart); missing partner step → 0;
beta fit on observed partner steps only. Tests: restart, beta with missing partner steps (38 pass). This was the
"ponytail" ceiling noted in sequential.py — retired.

**Period-4 PR after the missing-value fix — measured, PASS on the local gate** (`day3/steering_validate_p4_v2.log`):
merged 0.9371 (sd 0.0005) → PR 0.9324 (sd 0.0008), gain +0.0047 ≈ 6× sd; accuracy 0.907 → 0.903 (−0.004); privacy
2/3 → 3/3. Findings: james–mike / lucas–mike step corr 0.60 → 0.52–0.53, jacob–mary 0.548 → 0.514, lag-4 step acf
0.578 → 0.533, james acf3 0.579 → 0.552. Unchanged: lucas|john eta 0.59 (uncovered), sarah findings.
TabPFN step not run (daily quota); required before merge — run after 00:00 UTC.

**Loop automation (2026-12-10):** `scripts/day3_loop.py {prep,adversary,judge,defend,gate,all} K` — resumable state in
`day3/loop/pK/state.json`; prep starts from the merged base branch; defend runs headless Claude Code with
`docs/defender-prompt.md` (mandate-bound, no commit/push unless `--open-pr`); a finished period writes
`day3/loop/next_period` for cron. README section "Adversarial steering loop" has the commands. Test:
`tests/test_day3_loop.py` (order, resume, --force, counter); 42 pass. Not yet run end to end.

**Pure TabPFN generator, all 10 columns (2026-12-11) — measured, 1 seed** (`src/nogan_synth/tabpfn_seq.py`;
one TabPFNClassifier per column over observed values incl. a missing class; inputs lags 1–3 of all columns + t +
earlier columns of the row; no steering; same privacy core, period-4 train-only split, seed 42, referee = steering.toml):

| arm | local AUC | TabPFN AUC | accuracy | dcr_share | nndr | privacy |
|---|---|---|---|---|---|---|
| tree, no steering | 0.9943 | 0.9998 | 0.909 | 0.500 | 1.38 | pass |
| tree, merged steering (base_p3) | 0.9372 | 0.9968 | 0.905 | 0.503 | 1.18 | pass |
| TabPFN generator | **0.8536** | **0.9614** | 0.891 | 0.506 | 0.95 | pass |

Logs: `day3/tabpfn_full_p4.log`, `day3/tabpfn_full_p4_tree_arms.log`. Cost: key-2 usage 4.620M -> 6.108M (1.49M incl. three
TabPFN judges ~0.3M), wall 25.5 min. Accuracy −0.014 vs steered tree (not yet localised). Column order = file order
(not association order). Single seed: needs seeds 7, 11 before any claim beyond "this run".

**MOSTLY AI view of the TabPFN run vs the prize leaderboard (2026-12-11) — measured, NOT like-for-like.**
Re-scored saved arms with qa seed 42 (trn = generator fit 2000 groups, hol = val 4000 groups, period-4 train-only):

| arm | overall | overall_max | ratio | univariate | bivariate | coherence | qa disc AUC | dcr_share | nndr |
|---|---|---|---|---|---|---|---|---|---|
| tree, merged steering | 0.9048 | 0.9364 | 0.966 | 0.967 | 0.912 | 0.930 | 0.692 | 0.503 | 1.18 |
| TabPFN generator | 0.8909 | 0.9364 | 0.951 | 0.947 | 0.890 | 0.937 | 0.733 | 0.506 | 0.95 |

Prize stage 1, sequential, 28 qualified users (stage1-results.csv, github mostly-ai/the-prize-eval): winner Gandagorn
0.9717 vs max 0.9722 (ratio 0.9996), qa disc AUC 0.496; median best ratio ~0.983. Normalising by overall_max (rough,
conjectured comparable): tree ranks ~22/29, TabPFN ~23/29. qa's own discriminator disagrees with ours/TabPFN's judge:
it ranks TabPFN worse (0.733 vs 0.692); TabPFN loses mostly on univariate (marginals) — the selection step and/or
classifier calibration. Not comparable because: 2000 vs 20k training groups, own val half vs prize holdout, 1 qa seed vs 6.

**TabPFN generator: where single-column fidelity goes (2026-12-11) — measured, saved seed-42 CSVs vs val, TVD per step t.**
Two effects: (1) constant offset from t=0 (calibration-like): emily 0.094 vs tree 0.029; james/lucas ~0.11 at t=0–4;
(2) growth from t=5 (drift): emily/james/lucas 0.14 -> ~0.26 by t=7 while the tree stays ~0.08. t=9 (332 real rows)
is noisy for both. Outs added (off by default, 6 tests pass): `model_kwargs` -> TabPFNClassifier (softmax_temperature,
n_estimators, ...; not balance_probabilities, which pulls toward uniform); `prior_match` = per-step Saerens prior-shift
of the batch probabilities to the real per-step class frequencies (no extra API calls; fixes marginals by
construction, hides rather than fixes joint drift). CLI: `tabpfn_hybrid_trial.py none --period 4 --tabpfn-cols all
[--prior-match] [--softmax-temperature T] --tag _pm`. Not yet run live.

**Prior shift (`prior_match`) — measured, seed 42, no effect worth keeping** (`day3/tabpfn_full_p4_pm.log`, 21 min):
| arm | qa overall | univariate | bivariate | coherence | qa disc | local AUC | TabPFN AUC | dcr | nndr |
|---|---|---|---|---|---|---|---|---|---|
| tree steered | 0.9048 | 0.9667 | 0.9122 | 0.9302 | 0.692 | 0.937 | 0.9968 | 0.503 | 1.18 |
| TabPFN | 0.8909 | 0.9472 | 0.8903 | 0.9368 | 0.733 | 0.854 | 0.9614 | 0.506 | 0.95 |
| TabPFN + prior shift | 0.8916 | 0.9474 | 0.8907 | 0.9385 | 0.729 | 0.859 | 0.9629 | 0.499 | 3.08 |
Mean TVD over columns vs val by step band (t0 / t1–4 / t5–7 / t8–9): noise floor real fit vs real val 0.040 / 0.045 /
0.054 / 0.114; tree 0.048 / 0.061 / 0.069 / 0.149; TabPFN 0.062 / 0.064 / 0.107 / 0.210; +prior shift 0.065 / 0.070 /
0.104 / 0.195. Against its own target (fit rows) the shift only partly closes the gap (t5–7 0.105 -> 0.087).
**Partial retraction:** the "constant calibration offset at t0–4" was overstated — averaged over columns it is ~0.02 above
the real-vs-real noise floor (individual columns like emily were real outliers). The dominant single-column loss is the
drift at t>=5, which a marginal correction does not reach. Why the shift falls short of its target (conjectured): one
Saerens step not iterated to convergence, and the privacy selection reshapes the pool afterwards.

**Generator as a defender lever + accuracy guard (2026-12-11).** `[generator]` section in steering.toml
(`src/nogan_synth/steer/generator.py`: engine tree|tabpfn + late_weight / prior_match / softmax_temperature); wired
into `prep.synth`, `day3_prep.py` and `steering_validate.py`; guard allows `tabpfn_seq.py`. New `late_weight`
(sample_weight = (rows at t / rows at t=1)^-w; chosen over self-generated-history training, which has no correct
target for a synthetic history and costs ~1.2M tokens per fit). Gate gains `--max-acc-drop 0.005`: the judges alone
would pass the TabPFN engine at −0.014 accuracy. Fixed P4 PR (−0.004) still passes. 46 tests pass; guard ok.
Simulated defender PR: `day3/steering_pr_tabpfn.toml` = merged base_p3 + `[generator] engine = "tabpfn", late_weight = 1`.

**Late-step drift: cause found without API calls (2026-12-11) — measured, train-only split, random-forest stand-in
(100 trees, leaf 10) in place of TabPFN, raw 4000 groups, mean TVD vs val by step band (t0 / t1–4 / t5–7 / t8–9):**
| arm | t0 | t1–4 | t5–7 | t8–9 |
|---|---|---|---|---|
| real vs real (floor) | 0.040 | 0.045 | 0.054 | 0.114 |
| RF, seeds 42 / 7 | 0.046 / 0.043 | 0.046 / 0.047 | 0.092 / 0.088 | 0.209 / 0.207 |
| RF + late_weight 1 | 0.046 / 0.043 | 0.045 / 0.047 | 0.087 / 0.084 | 0.206 / 0.213 |
| RF + length_feature | 0.044 / 0.045 | 0.046 / 0.048 | **0.056 / 0.056** | **0.133 / 0.133** |
The stand-in reproduces TabPFN's pattern (TabPFN: 0.062 / 0.064 / 0.107 / 0.210). `late_weight` = seed noise (dropped
as the fix). Cause: group length predicts content from step 0 (step-0 TVD long ≥8 vs short ≤6: james 0.72, emily
0.69, lucas 0.61, mike 0.40, jacob 0.26 vs random-split 0.02–0.08) and the generator drew content blind to the
length it had already drawn. `length_feature` (all models see L) removes the step 5–7 drift to the floor.
HistGB stand-in was unusable (0.42 TVD from t1: overconfident over 60 classes). TabPFN `sample_weight` is
"Experimental" in tabpfn_client 0.11.5 and may be rejected server-side — not needed now. Open: the tree engine is
also length-blind (t5–7 0.069) — a `length` history template would be the tree-side lever.
Simulated PR `day3/steering_pr_tabpfn.toml` now uses `length_feature = true` (not late_weight).

**Tree length input (2026-12-11) — measured, raw generation (no privacy step), 2 seeds, mean TVD vs val:**
`SequentialAutoregressiveSynthesizer(length_feature=True)`: the first-row tree draws the length jointly with row 0
(a real length from a leaf), every transition tree sees it. Lever: `[generator] engine = "tree", length_feature = true`.
| arm (mean of seeds 42, 7) | t0 | t1–4 | t5–7 | t8–9 |
|---|---|---|---|---|
| floor | 0.040 | 0.045 | 0.054 | 0.114 |
| bare | 0.050 | 0.048 | 0.057 | 0.140 |
| bare + length | 0.052 | 0.046 | 0.055 | 0.115 |
| merged steering | 0.050 | 0.061 | 0.068 | 0.142 |
| merged steering + length | 0.052 | 0.062 | 0.068 | 0.121 |
The tree drifted far less than TabPFN; length closes only the t8–9 gap. The steered arm's extra t1–7 error vs bare
comes from the steering (target transforms), not length. Side finding (pre-existing, not fixed): `_initial_frame`
uses groupby `.first()`, which skips NaN, so "row 0" borrows later values (jacob missing at row 0: 0.827 true vs
0.824; sarah 0.157 vs 0.148). Local CI gate running: `day3/steering_pr_treelen.toml` vs base_p3.
**Tree length PR — local CI gate PASS** (`day3/steering_validate_treelen.log`, 3 seeds, no TabPFN step; judge = base_p3's
13 referee features, so control 0.9289 is not comparable to the 19-feature runs): AUC 0.9289 (sd 0.0016) -> 0.9188
(sd 0.0028), gain +0.0101; accuracy 0.9068 -> 0.9121 (+0.0053, all three seeds 0.911–0.913 vs 0.906–0.907); privacy
3/3 both arms, dcr 0.503 -> 0.507. First steering change in this project that raises MOSTLY AI accuracy.
TabPFN-judge step still to run (~0.2M tokens) before merge.

**TabPFN engine + length_feature — CI gate PASS, seed 42 only** (`day3/steering_validate_tabpfn.log`, 10 min, key 1
~1.39M tokens; control = merged tree steering base_p3, judge = 13 referee features):
| arm | local AUC | TabPFN AUC | accuracy | dcr_share | nndr | privacy |
|---|---|---|---|---|---|---|
| tree, merged steering | 0.9349 | 0.9966 | 0.9061 | 0.508 | 0.74 | pass |
| TabPFN + length | **0.7591** | **0.8324** | **0.9176** | 0.505 | 1.26 | pass |
All four checks pass. Versus TabPFN without length (earlier run, same seed): local 0.854 -> 0.759, TabPFN judge
0.961 -> 0.832, accuracy 0.891 -> 0.918 — length was the missing piece. Also beats tree + length (accuracy 0.912).
Single seed: the mandate asks for seeds 7 and 11 before a merge (~2.6M tokens); user chose to base day 5 on it.

**Day 5 run (TabPFN base), started 2026-12-11.** `steering.toml` = P4 PR steering (19 referees; saved as
`day3/steering_pr_p4.toml`) + `[generator] engine = "tabpfn", length_feature = true`. prep (key 2): train 10,000 groups
(periods 1–5), holdout 2,000, 7.2 min, key-2 usage 7.392M -> 8.615M (1.22M). Adversary (Autofit, key 1) running.
Plan: judge on key 1 today; defend + gate after the 00:00 UTC quota reset.
Day 5 adversary (Autofit, key 1: usage 6.096M -> 8.016M, 1.92M, 6.6 min):
- fidelity `04cc68` (period-5 holdout vs TabPFN-base synthetic): baseline **0.786** (day 4 vs tree steering: 0.990;
  P3: 0.994). Best 0.792 `positional_diffs` (per-position step changes of the 7 numeric columns, +0.005);
  `cat_change_flags` 0.791; ensemble 0.795. Position matters: summaries-only lost 0.029.
- drift `5afa4c` (period 5 vs 4, real vs real): best 0.517, baseline 0.509; Autofit: all within noise (SE ~0.009) — no drift.
Day 5 judge vs the real period-5 holdout (`day3/loop/p5/judge.csv`, key 1 ~0.2M, 2.8 min; qa seeds 42/1):
| arm | local AUC base / +19 referees | TabPFN AUC | accuracy | dcr_share | privacy |
|---|---|---|---|---|---|
| bare tree | 0.952 / 0.991 | 0.9996 | 0.890 | 0.525 / 0.512 | 1/2 |
| TabPFN base (+length) | **0.680 / 0.727** | **0.784** | **0.906** | 0.517 / 0.510 | 2/2 |
Day 4 holdout for reference (`day3/p4_eval.csv`): current tree steering 0.854 / 0.870, TabPFN 0.990, accuracy 0.887,
privacy 1/2. Remaining stages (defend, gate) after the 00:00 UTC quota reset.

**Correction (2026-12-11): "steering matters less on the stronger generator" — retracted as stated.** I claimed Autofit
gave the tree concrete findings but TabPFN + length none, so further steering would yield less. Two errors:
(1) Autofit's increment was equally small on the tree (day 4: 0.990 -> 0.993, +0.003) as on TabPFN (+0.005); the tree's
findings came from the train-only diagnostics, not from Autofit's gain. (2) The PR 04 gate's per-finding table
(period-4 train-only, seed 42) shows TabPFN + length *regresses* on the multi-step findings the tree steering fixed —
james lag-3 step reversal AUC 0.509 -> 0.594, james acf3 0.572 -> 0.643, david acf3 0.558 -> 0.611 (floor ~0.51-0.52) —
while fixing sarah missing count 0.627 -> 0.518 and constfrac 0.571 -> 0.513. Steering therefore has concrete targets on
the stronger generator (e.g. longer lags / step inputs for TabPFN); whether its gains are smaller is untested.

**Autofit given more experiments (2026-12-11) — measured.** Continued day-5 fidelity session `04cc68` by 10 (no hint;
local Claude Code login; key 1 ~1.05M TabPFN tokens; Claude $0.597 -> $1.519). Best 0.7918 (#9) -> 0.7962 (#19
`diff_corr`), +0.0099 over baseline (~1 SE); ensemble 0.7954 -> 0.7987; new bests #16 (sarah non-zero timing),
#18 (cross-column level correlation), #19 (step-change correlation); #15 found mike's -1 sentinel (961 cells).
James lag-3 step reversal still not named. All three 10-experiment sessions had their best at #8–#10 (budget-bound).
Idea log: `docs/autofit-ideas.md` (new repo), generated by `scripts/autofit_ideas.py`.

**Day 4 → 5 simulated PR (2026-12-14) — measured.** `scripts/simulate_pr.py 5 --autofit-iterations 30`; logs in
`docs/runs/p4-to-p5/`. Autofit fidelity `66f3f9` best 0.8027 (#29 eta_john_only, +0.016), drift `4385b7` ≤ 0.516.
Defender: `[generator] lags = 4` + referees acf david k4 step, cat_eta mike|john. Gate (seed 42, key 1, 2.85M):
PASS, local 0.764 -> 0.689, TabPFN 0.825 -> 0.763, accuracy 0.925 -> 0.929. Holdout compare (key 1, 1.54M): TabPFN
judge 0.784 -> 0.717, local 0.680 -> 0.617, accuracy 0.906 -> 0.906, privacy 2/2. Not fixed: eta mike|john
0.561 -> 0.554. Bug fixed: a crashed gate (429) was recorded as done/failed. Retracts the expectation (notes §3) that
steering would yield less on the stronger generator, for this step. Not merged into steering.toml (awaits a human).

**Period-5 arms vs the Prize leaderboard (2026-12-14) — measured, NOT like-for-like.** `scripts/qa_breakdown.py`
(local, qa seeds 42+1, mean) on the sandbox arms; output `docs/runs/p4-to-p5/qa_breakdown*.csv`. Ratio = overall /
overall_max (0.9209 on our p5 holdout); leaderboard ratio = best score / 0.9722, 28 qualified sequential users
(stage1-results.csv, github mostly-ai/the-prize-eval).

| arm | overall | ratio | rank /29 | univariate (max 0.974) | bivariate | trivariate | coherence | qa disc (real-real 0.56) |
|---|---|---|---|---|---|---|---|---|
| tree, no steering | 0.8896 | 0.966 | 22 | 0.953 | 0.894 | 0.780 | 0.932 | 0.692 |
| merged (TabPFN + length) | 0.9070 | 0.985 | 14 | 0.962 | 0.914 | 0.805 | 0.947 | 0.594 |
| PR (lags = 4) | 0.9060 | 0.984 | 14 | 0.961 | 0.911 | 0.801 | 0.951 | 0.593 |

Leaderboard: winner 0.9995, median 0.9833. Single columns: length conditioning fixed emily/james/lucas (0.93-0.94 ->
0.97-0.98); TabPFN is still worse than the tree on sarah (0.991 -> 0.977 PR), mary (0.974 -> 0.962), jacob/mike
(~0.975-0.983 -> ~0.975); PR helps jacob/mike/sarah vs merged, slightly hurts james/lucas. Univariate gap to max 0.013.
Not like-for-like: ~5k vs 20k training groups, own period-5 holdout, 2 qa seeds vs 6.
