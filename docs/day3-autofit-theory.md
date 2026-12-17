# Day 3 (Track B) — Autofit as adversary for incremental synthesis: theory

Status: design only, nothing run yet. Claims labelled **measured** / **conjectured**.

## Data facts (measured, 2026-12-10)
`csv/sequential-training.csv`: 154,456 rows, 11 cols (`group_id` + 10), 20,000 groups,
5–10 rows per group (mean 7.7). No timestamp: group order is arbitrary, order inside a group is implicit.

**Consequence:** the "tail" is not a time tail. Groups are exchangeable, so rolling increments
measure a **learning curve** (more data from the same distribution), not **drift**. If we want the
"what changed tonight" story to show real change, we must make drift on purpose (e.g. order
groups by a column, or shift a marginal in later chunks). Decide this before building.

## Split (unit = group, never row)
1. `H` — fixed real holdout, e.g. 4,000 groups, reserved first, never trained on. Every
   comparison is against `H`, so step-to-step numbers can be compared.
2. Remaining 16,000 groups, in a fixed shuffled order: base `B_0` of size n0, then increments
   Δ (e.g. 1,000 groups), so the training set is `T_k = B_0 ∪ Δ_1 ∪ … ∪ Δ_k` (expanding window).

## Minimum viable set n*
Define by a test, not by eye. For each n on a coarse grid (e.g. 500, 1k, 2k, 4k, 8k, 16k groups):
fit synth on `T(n)`, sample `S(n)` with |S| = |T(n)|, then measure
- **fidelity**: Autofit real-vs-synthetic AUC on (`T(n)` or `H`) vs `S(n)` → want ≈ 0.5
- **utility**: TSTR = train on `S(n)`, test on `H`; TRTR = train on `T(n)`, test on `H`
- **privacy**: DCR share of `S(n)` w.r.t. `T(n)` vs an equal-size slice of `H` → want ≈ 0.5

n* = smallest n where TSTR ≥ TRTR − ε **and** privacy passes. "TSTR close to TRTR" is the right
target, not absolute AUC: a small real set is itself a weak teacher, so we compare the synth to the
real data it had, not to the 16k ceiling.

Conjectured shape: utility saturates early; privacy is the binding constraint at small n.
From the flat-data work (see memory: prize findings), privacy depends on rows per leaf, so
`min_samples_leaf` must **scale with n** (fixed msl=60 at n=500 groups ≈ a handful of leaves = blur;
msl=2 = copying). Treat msl/n as the knob, not msl.

## Rolling phase (after n*)
Each step k: refit on `T_k` (autoreg has no incremental update; refit is cheap), sample, run the
three measures above. Autofit is used at every step:
- discriminator run → AUC_k + which features/lags expose `S_k` (its report = the "what changed")
- TSTR run → utility_k
- steering: features flagged as giveaways become `select_subset` target pairs / per-column msl for
  step k+1. **Before/after** of that steering is the judged evidence.

Control: also refit with steering off, so we can separate "more data" gain from "steering" gain.

## Open decisions
- TSTR target: sequential data has no natural label. Options: one column given the rest, or
  next-row prediction (lag-1). Next-row tests the sequential structure; one column is simpler.
- Discriminator input: per-row (with lag features) or per-group aggregates. Per-row alone misses
  sequence errors; add group-level features (length, within-group std/diffs).
- Drift: none vs injected (see above).
- TabPFN generator variant: add later as a second synth in the same loop, same metrics, 5k-row start.
- Autofit interface/cost: unknown until docs are linked. ~3 Autofit runs per step × steps adds up.

## Decisions (2026-12-10)
- **Order:** `group_id` (random 8-hex, measured) mapped to 0..19999 by first appearance in the file.
  Fixed and reproducible, but it carries no signal → increments are i.i.d. (learning curve, no drift).
- **Label:** Autofit's task = real (1) vs synthetic (0). High AUC = synth failing; Autofit's
  "win" is our loss signal. TSTR dropped from the core loop (a synthetic-only train set has one class).
- **Unit = group:** one row per group (row features + group aggregates), so no group is split
  across CV folds (row-level CV would leak within-group rows → inflated AUC).
- **Features:** we supply baseline aggregates (length, per-col mean/std/first/last, lag-1 diffs);
  Autofit is asked to propose more from the training data at setup. Its proposals are logged as
  steering evidence.
- **Eval hygiene:** real side of the discriminator set = holdout `H` groups (never trained on),
  balanced with an equal number of synthetic groups, so AUC measures distribution gap, not memorisation.

## Autofit mapping (from github.com/PriorLabs/autofit + docs.priorlabs.ai/autofit, read 2026-12-10)
Interface for the integration: **CLI** (Track B wants something triggerable without opening Claude Code).
Per step k:
```
autofit start disc_k.csv --target is_real --metric roc_auc --drop group_id \
  --context "<what the rows are, how synth was made, what last step flagged>" --max-cost <cap>
```
- One row per group (wide: positions 0..9 × 10 cols, padded + length + our baseline aggregates).
  Each row is a group, so Autofit's plain CV is already group-safe; no reliance on its
  grouped-data/fold-column path (custom fold input is undocumented).
- Feature proposals: Autofit's agent writes features itself (documented: domain features, group
  statistics). The wide layout gives it raw material to find sequence giveaways. Its experiment
  diffs in `autofit-report-<session>.html` are our "which features expose synth" signal
  (feature importances are NOT documented).
- Steering in: `--context` at start, `autofit steer "<text>"` mid-session.
- Carry-over test: `autofit score disc_{k+1}.csv -s <session_k>` = does last night's discriminator
  still catch tonight's synth? Drop in AUC = steering fixed known giveaways. (conjectured useful;
  `score` semantics only lightly documented)
- Not read yet: continue-a-session, control-token-costs, metering, temporal-data pages.

Costs/risks:
- Agent default = Opus 5.5 high effort, 20 experiments/session. Plan budget 10 for MVS grid
  (6 sessions) and rolling steps; cap with `--max-cost`. TabPFN API metered per experiment.
- Rows go to api.priorlabs.ai. Data = public MOSTLY AI prize set, so acceptable, but still outward.
- `pipeline.pkl` loading runs agent-written code: load only our own sessions.
- **Decision (user, 2026-12-10):** TabPFN API is fine for this public dataset / Day 3 entry. Privacy-sensitive
  versions must run TabPFN locally. Open: does Autofit support a local TabPFN backend? (not in pages read)

## Five-night plan (2026-12-10) — supersedes "Split", "Minimum viable set" and "Rolling phase" above
Why the change: a fixed holdout reused for steering stops being independent (the synth gets tuned to
it). Test-then-train avoids that: every batch is scored before anything has seen it.

**Schedule** (groups in fixed order 0..19999): base = 0..9999. Night k = 1..5: fresh real batch
`[10000+2000(k-1), 10000+2000k)`; synth trained on all groups before it; batch then joins training.
After night 5 the synth refits on all 20k but nothing fresh is left to score it.

**Night 1 viability grid:** synth on first n ∈ {500,1k,2k,4k,8k,10k} groups, each scored vs the
night-1 batch by the referee → learning curve; is 10k past the plateau? (no steering yet, so reusing
the batch is fine). ~0.6M tokens.

**Arms:**
- control = plain `SequentialAutoregressiveSynthesizer` refit on the growing data, no steering.
- steered = same + steering from night k-1 Autofit findings (planned mechanism: oversized pool +
  `select_subset_sequential` on summaries extended with the flagged features, and/or leaf size).
  Night 1 steered == control. Not built yet.
- Autofit features are used by the referee for scoring only, never in training of either arm.

**Judges:**
- Autofit (agent + TabPFN-4): real-vs-synth on the steered arm, every night. Discovery + steering.
- Referee (`scripts/day3_referee.py`): plain TabPFN-4, stratified 8-fold CV AUC, no agent. Same judge
  on both arms (and drift tables) each night. Baseline features + Autofit features frozen from
  earlier nights.
- Drift: batch k (`is_new`=1) vs 2000 earlier real groups (0). **Autofit on nights 1, 4, 5**; referee
  every night. Data are i.i.d. by construction, so true drift AUC = 0.5; Autofit's excess over 0.5
  = optimism of its feature search = **noise floor** for real-vs-synth AUCs.

**Noise:** 2k vs 2k → AUC SE ≈ 0.009 (Hanley–McNeil, AUC≈0.6, computed; CV adds variance).

**Budget (TabPFN tokens):** grid 0.6M + steered Autofit 5×~1M + referee ~1M + drift Autofit 3×~1M
≈ 9.6M of 20M (per-experiment 96k from estimate_cost; Autofit refit/ensemble overhead unmeasured).

**Scripts:** `day3_prep.py grid | night k` (tables), `day3_referee.py` (scoring),
`day3_estimate.py` (free token quote). Smoke test night 1 (measured): 12 s, disc_control_1 and
drift_1 = 4000×134, balanced 2000/2000, batch ids 10000..11999.

## Drifted branch (nights 4, 5) — parallel to the clean nights
`day3_prep.py night k --drift` (k = 4, 5) writes the same tables with a `_drift` suffix. Injected
drift with known ground truth, all values kept on the real value grid (an off-grid shift would be
caught as a precision artefact, not a distribution change):
- **marginal:** `emily` share of A0 rows recoded to A1 — 15% night 4, 30% night 5
- **sequential:** `lucas` row order reversed within 25% / 50% of groups. `lucas` is the only column
  with a within-group trend (−0.17 sd/step, measured; others ≈ 0), so this flips the trend while
  leaving every marginal exact. Only sequence features (diffs/positions) can detect it.
Night 5's drifted training data includes the drifted night-4 batch (drift accumulates as in production).
Checked (measured, night 5): emily A0 0.244→0.170, A1 0.218→0.291; lucas diff/sd −0.172→0.002;
lucas mean unchanged (2.2354). `tests/test_day3_prep.py` asserts the invariants.

Questions this branch answers: does Autofit's drift session flag `emily` and a lucas-diff feature
(ground truth)? Is the sequential drift found at all? How do the referee's drift AUCs compare clean
vs drifted, given the night-1 noise floor? Does the control synth (trained on drifted history) lag?
Extra cost: Autofit drift on 4_drift, 5_drift (+~2M) + referee on drifted tables (~0.4M).

## Night-1 grid results (2026-12-10) — RETRACTION of "file order carries no signal"
**Retracted:** "group_id order carries no signal → increments are i.i.d." I only checked the id
format, not content vs position. Wrong: the file is in regime blocks.
- Measured, per 2k-group block in file order: mean seq length 6.0–9.4, james mean 27.4–42.6, alice V0
  share 0.15–0.45 — large block-to-block shifts.
- Referee (TabPFN API, file order, real batch = groups 10000–11999): grid AUC 1.0000 at n = 500, 1k, 2k,
  4k; 0.9999 at 8k, 10k. 576k tokens used. Uninformative: dominated by drift between file blocks.
- Local proxy (HistGradientBoosting, 8-fold CV, free; NOT the TabPFN referee):

| order | n=500 | 2k | 4k | 10k | real-vs-real (batch vs 2k earlier) |
|---|---|---|---|---|---|
| file order | 0.998 | 0.987 | 0.982 | 0.968 | **0.939** (natural drift) |
| shuffled (seed 0) | 0.924 | 0.922 | 0.913 | 0.911 | **0.521** (≈ null) |

Implications:
1. Shuffled order restores i.i.d. (real-vs-real ≈ 0.52 = proxy noise floor).
2. With shuffling, the control learning curve is nearly flat (0.924 → 0.911 from 500 to 10k groups):
   data volume is not the bottleneck, synthesizer structure is. No "saturation via more data" to show;
   gains have to come from steering.
3. File order is a ready-made **natural drift** dataset (real-vs-real 0.94) — a candidate to replace
   or add to the injected drift.

## Nine-night plan (user decision 2026-12-10) — supersedes "Five-night plan" schedule
- **Order:** seeded shuffle (`ORDER_SEED = 0`) → i.i.d. batches. Base = 2k groups, batch = 2k, **9 nights**
  (night k batch = groups [2000k, 2000(k+1))).
- **Injected-drift branch:** moved to the last two nights, **8 and 9** (same ramp: emily 15%/30%,
  lucas reversal 25%/50%). Measured on night 9: emily A0 0.192→0.134, A1 0.204→0.261; lucas
  diff/sd −0.166→0.002; lucas mean unchanged 2.379.
- **Natural-drift branch:** full 9-night run in **file order** (`--order file`, suffix `_file`), the
  file's regime blocks being the drift (real-vs-real 0.94 on the proxy). No ground truth.
- Grid mode removed (it answered its question: base size; see grid results above). `grid_n*` tables deleted.
- Budget not yet re-estimated for 9 nights × (steered Autofit + referee both arms) + drift sessions
  + `_file` branch; re-quote before running.

## Sliding-window arm + what "synth vs tomorrow" measures (2026-12-10)
- `--window 2000` (suffix `_win2000`): synth trained on the last 2k groups only (night 1 == cumulative).
  Its drift table = batch k vs the window, i.e. day-over-day drift. Built for file-order nights 1–3.
- Comparing night-k synth with night-(k+1)'s real batch evaluates the synth as a **distributional
  forecast** of tomorrow (not row-level prediction). Under i.i.d. (shuffled) that equals ordinary
  held-out fidelity. Under drift it is **synth error + staleness**; the drift table (real past vs real
  tomorrow) measures staleness alone. Pure fidelity to the training period would need a same-period
  holdout (not built; costs training data).

## Five-day same-period design (2026-12-10) — supersedes the nine-night plan
User decision: 5 days × 4k groups, each day split 50/50 into train_k / hold_k; holdouts never trained
on; fidelity tested on the same day's holdout, never the future (holding out the future mixes drift
into the test). Day-1 drift table = hold_1 vs train_1 (same-period null → noise floor).
Canonical write-up: `docs/day3-design.md`.

## Day 1 results (shuffled order, 2026-12-10) — measured
| check | value |
|---|---|
| local proxy (HistGB) fidelity / null | 0.955 / 0.503 |
| referee (TabPFN, 8-fold) fidelity / null | 0.9993 / 0.5092 |
| Autofit fidelity (3caf0f, 10 exp) | best 0.9994, ensemble 0.9996, baseline 0.9991 |
| Autofit null (fd82c1, 10 exp) | best = baseline 0.5167, ensemble 0.5180; no experiment beat chance (0.487–0.508) |
| mostlyai qa full report (20 s) | overall 0.8975 (uni 0.967, biv 0.909, tri 0.785, coh 0.929); dcr_share 0.525; nndr_ratio 0.756 (below 0.77 floor); disc AUC 0.669 |
| fast qa script (same data, different sampling) | dcr_share 0.526, nndr_ratio 0.890 — nndr is sampling-noisy; use the full report, multi-seed |
TabPFN tokens used to date: 2.688M of 20M.

Autofit fidelity giveaways (single-feature descriptive AUCs; label 1 = real):
- residual persistence: `lucas__jres_acf1` 0.884, `james__jres_acf1` 0.787 (real groups stay off the usual
  lucas/james relation for several steps)
- co-movement: `dcorr__james_lucas` 0.810 (tighter in real)
- 2–3-step oscillation higher in synth: `james__acf3` 0.786, `david__acf3` 0.723, `james__acf2` 0.709
- `sarah__nmissing` 0.631 (more missing in synth); categoricals contribute little
Ablations: given aggregates 0.9976 → + cross-column 0.9988 → + lag/run features 0.9992 (= with raw positions).
Interpretation (conjectured): all point to the lag-1 chain lacking a persistent group-level state. First
steering target = structural (group-level conditioning / lag-2), not resampling on flagged statistics.
Noise floor for Autofit ≈ 0.52 (null session): its feature search does not manufacture separation.
Reports: day3/autofit/autofit-report-{3caf0f,fd82c1}.html

## First steering build + local day-1 debug (2026-12-10) — measured, local only
Built: `nogan_synth/steer/history_features.py` (templates lag / running_mean / delta / missing_count /
lag_residual, TOML-loaded), `SequentialAutoregressiveSynthesizer(history_features=...)` (context computed
on real sequences for fit, recomputed on generated rows per step via a placeholder row), `steering.toml`
(9 features mapped from session 3caf0f), `day3_prep.py --steering/--period-size/--train-frac`, dtype fix
in `wide_features` (pivot left numeric positions as object). Tests: tests/steer (9) incl. a no-lookahead
contract test, mutation-checked (a shift(-1) feature is caught).
Checked and dropped: same-seed-per-step in sequential sampling — no effect (proxy 0.923 vs 0.925).

Day 1 (train_1 = 2k groups, scored on hold_1 — the hold the findings came from, so debug only, not evidence).
Proxy = HistGB 8-fold; QA = full mostlyai report, mean of seeds 42/1/2:
| arm | msl | proxy AUC | QA overall acc | dcr_share | nndr_ratio (3 seeds) |
|---|---|---|---|---|---|
| control | 9 | 0.953 | 0.8972 | 0.524 | 0.79 / 0.87 / 0.84 ✅ |
| steered | 9 | 0.930 | 0.8955 | 0.521 | 0.35 / 0.74 / 0.45 ❌ |
| steered | 18 | 0.948 | 0.8970 | 0.524 | 0.69 / 0.14 / 0.27 ❌ |
| steered | 36 | 0.965 | 0.8954 | 0.518 | 0.75 / 0.77 / 0.80 borderline |
| steered | 72 | 0.975 | 0.8874 | 0.510 | 0.85 / 1.05 / 1.99 ✅ |
Reading: steering helps fidelity a little (−0.02 proxy) but costs privacy (more context → purer leaves →
near-copies); restoring privacy via leaf size erases the gain. Accuracy KPIs do not move. nndr is very
noisy at 2k groups (one seed 0.14, another 0.69). Leads (conjectured): fewer context features (top
persistence family only); forest predictor (flat-data result: forest lets leaves be ~6× smaller while
passing privacy); more data on later periods.

## Day-1 core sweep: tree vs forest, full vs persistence-only steering (2026-12-10) — measured, local
One synth sample per config (seed 42), QA mean over qa seeds 42/1/2; hold_1 (debug only).
Earlier rows for reference: tree control msl9 proxy 0.953, nndr 0.79/0.87/0.84; tree full msl9 0.930, nndr fail.
| predictor | arm | msl | proxy | acc | dcr | nndr (3 qa seeds) |
|---|---|---|---|---|---|---|
| tree | persist | 9 | 0.940 | 0.8974 | 0.525 | 0.72 0.81 0.73 ❌ borderline |
| tree | persist | 18 | 0.955 | 0.8954 | 0.517 | 0.62 0.68 0.61 ❌ |
| forest | control | 3 | 0.965 | 0.8977 | 0.527 | 0.10 0.10 0.01 ❌ |
| forest | control | 5 | 0.970 | 0.8962 | 0.523 | 0.90 0.89 1.34 ✅ |
| forest | control | 9 | 0.975 | 0.8952 | 0.516 | 0.62 0.55 0.63 ❌ |
| forest | full | 3 | 0.948 | 0.8956 | 0.527 | 0.04 0.04 0.04 ❌ |
| forest | full | 5 | 0.945 | 0.8925 | 0.515 | 0.94 0.98 0.41 ❌ |
| forest | full | 9 | 0.957 | 0.8941 | 0.520 | 0.56 0.58 0.57 ❌ |
| forest | persist | 3 | 0.952 | 0.8963 | 0.524 | 0.32 0.35 0.25 ❌ |
| forest | persist | 5 | 0.947 | 0.8971 | 0.522 | 0.84 2.01 0.84 ✅ |
| forest | persist | 9 | 0.966 | 0.8958 | 0.518 | 0.50 0.52 0.52 ❌ |
Reading:
- nndr is NOT monotonic in leaf size (forest msl 5 passes, msl 3 and 9 fail) → it is dominated by the single
  synthetic sample, not the setting. A per-config verdict needs several synth seeds, not just qa seeds.
- Forest does not beat tree here: forest control 0.965–0.975 vs tree control 0.953 (opposite of the flat-data
  result, at 2k groups).
- Steering gains are 0.01–0.02 proxy, comparable to noise. Accuracy KPIs flat (0.892–0.898) everywhere.
- Candidates that passed: forest persist msl5 (0.947), forest control msl5 (0.970); tree control msl9 (0.953)
  passed earlier. Tree persist msl9 (0.940) borderline.
