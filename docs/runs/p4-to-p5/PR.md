# Steering PR, period 5 (simulated)

Autofit: 30 fidelity / 10 drift experiments. Loop exit code 1. Full log: `run.log`.

# Steering P5: TabPFN generator lags 3 -> 4, two referees

**Status: gate NOT passed — not run to completion.** The seed-42 gate died in the control arm on a TabPFN API
`HTTP 429 Daily usage limit reached (5,000,000 tokens), resets 2026-12-15 00:00 UTC`. No arm finished and nothing
was cached (`day3/loop/p5/gate_draft.log`). Do not merge until the gate has been re-run after the reset (this is
the second and last allowed run under the brief).

## 1. Findings answered

| session | feature (experiment) | AUC | seen in periods | noise floor (drift session) |
|---|---|---|---|---|
| 66f3f9 fidelity | step differences (009_step_diffs, 012_diffs_second_order) | 0.7906 / 0.7915 vs baseline 0.7863 | P5 day-5 04cc68 (`positional_diffs` 0.792), P5 66f3f9 | 4385b7: best 0.5155, baseline 0.5093 |
| 66f3f9 fidelity | within-sequence eta² of numerics by john (029_eta_john_only) | 0.8027 (+0.0163) | P4 03de87 (`010_cat_num_eta`), P5 66f3f9 | same |
| 66f3f9 fidelity | within-sequence cross-source level corr (017_cross_source_corr) | 0.7959 (+0.0095) | P5 04cc68 (#18), P5 66f3f9 | same |

Drift session 4385b7 (real P5 vs real P4): every experiment 0.491–0.516, incl. `007_temporal_structure` (lag-1 acf,
21 within-row cross-column correlations) at 0.5094. None of the fidelity findings wins there → synthesis error, not
drift (measured, from the two reports).

Main fact (measured): the fidelity *baseline* — plain TabPFN on the raw wide table — is already 0.786. Autofit's
engineered features add at most +0.018 (ensemble 0.8044). Most of the giveaway is in the raw per-position values.

## 2. Change

- `[generator] lags = 4` (was the default 3). Existing option, no code. Rationale (structural): step autocorrelation
  at lag k needs the levels at t−k and t−k−1. With lags 1–3 the TabPFN generator cannot see the step 3 back, yet
  the strongest real step reversal is at lag 3 (train-only P5 real val: james −0.527, david −0.430). The P4 gate's
  per-finding table showed TabPFN + length regressing on exactly this (james lag-3 step reversal AUC 0.509 → 0.594).
  Answers the repeated step-difference finding. Effect on the eta² and cross-corr findings: **conjectured** only
  (longer context = more of the group visible per draw); untested.
- Chose 4 over 5 (rule 7, fewer inputs): +10 inputs instead of +20, less copying risk and API cost. Lag-4 step
  reversal (james −0.300, david −0.269 real) stays out of reach; `lags = 5` is the next step if the gate shows the
  lag-3 referees move.
- `[[referee]]` acf david k=4 step (twin of the existing james k=4 step referee).
- `[[referee]]` cat_eta mike | john (answers the john-eta finding as a judge statistic; lucas | john already present).
- `[meta] period = 5`.
- Not changed: `[[history]]` / `[[target]]` — ignored under `engine = "tabpfn"`, so they cannot move the gate.

## 3. Uncovered

- john → numeric eta² (strongest single finding, +0.016): no TabPFN-side mechanism targets it. Direction under
  TabPFN unknown — the only train-only pairs table this period (`steering_diagnose.py --pairs`) ran the **tree**
  engine, because `steering_diagnose.py` ignores `[generator]` (it calls `prep.synth` without `engine`). Its tree
  numbers (lucas|john real 0.466 vs 0.574, mike|john 0.428 vs 0.511) do not describe the TabPFN base. Fixing the
  script is outside the allowed paths (human PR): pass `load_generator(p)` into `prep.synth`.
- The 0.786 raw-table baseline itself: no single finding explains it; needs a per-column TabPFN-engine table
  (`--per-column`) after the quota reset.

## 4. Validation

Tests: `pytest tests/steer tests/test_sequential.py tests/test_day3_prep.py tests/test_select_dcr_balanced.py
tests/test_tabpfn_hybrid.py -q` → **42 passed** (no code changed). Config parses: `load_generator` →
`('tabpfn', {'length_feature': True, 'lags': 4})`; referees 19 → 21.

Gate (`steering_validate.py steering.toml --base day3/loop/p5/base_steering.toml --synth-seeds 42`): **failed to
run** — HTTP 429 in the control arm's sampling, no AUC / privacy / accuracy numbers. To run after
2026-12-15 00:00 UTC (expect ~1.3M tokens control + ~1.5M steered, seed 42 only):

    .venv/bin/python scripts/steering_validate.py steering.toml --base day3/loop/p5/base_steering.toml --synth-seeds 42 --summary day3/loop/p5/gate_draft.md

## 5. Decision log

See the "Period 5 (defender, 2026-12-14)" entry in `docs/day3-decisions.md`.

## CI gate

## Steering validation — `steering.toml` (period 5, train-only split, fit 5000 / val 5000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 21 referee features)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.7637     NaN    0.9246      0.504      0.9105           1.0
steered  0.6888     NaN    0.9289      0.498     54.8880           1.0
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.0749 > 0.0000
- ✅ accuracy 0.9246 -> 0.9289, drop <= 0.005
- ✅ TabPFN referee gain 0.8249 -> 0.7629 (+0.0620) > 0

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.595         3.594         3.604      0.508        0.501        0.502      -0.001
ref__acf2__david              -0.269        -0.159        -0.226      0.505        0.565        0.521       0.043
ref__acf2__james              -0.286        -0.149        -0.234      0.506        0.577        0.526       0.051
ref__acf3__david              -0.480        -0.267        -0.403      0.500        0.615        0.546       0.069
ref__acf3__james              -0.565        -0.269        -0.473      0.506        0.659        0.559       0.100
ref__constfrac__sarah          0.673         0.673         0.671      0.500        0.503        0.502       0.001
ref__corr__david__james       -0.712        -0.738        -0.729      0.504        0.506        0.521      -0.015
ref__corr__james__mary         0.310         0.281         0.282      0.502        0.524        0.526      -0.002
ref__dacf3__david             -0.303        -0.184        -0.326      0.513        0.552        0.512       0.040
ref__dacf3__james             -0.445        -0.244        -0.438      0.504        0.598        0.510       0.088
ref__dacf4__david             -0.160        -0.011        -0.035      0.504        0.552        0.546       0.006
ref__dacf4__james             -0.234         0.012        -0.023      0.503        0.585        0.575       0.010
ref__dcorr__jacob__mary        0.626         0.577         0.573      0.502        0.510        0.514      -0.004
ref__dcorr__james__lucas       0.934         0.923         0.925      0.508        0.519        0.515       0.003
ref__dcorr__james__mike       -0.243        -0.264        -0.249      0.507        0.517        0.506       0.011
ref__dcorr__lucas__mike       -0.229        -0.248        -0.232      0.506        0.515        0.503       0.012
ref__eta__lucas__john          0.466         0.546         0.536      0.506        0.575        0.565       0.010
ref__eta__mike__john           0.428         0.494         0.487      0.508        0.561        0.554       0.007
ref__nmissing__sarah           1.199         1.170         1.198      0.500        0.501        0.501      -0.000
ref__resacf__james__lucas      0.927         0.908         0.908      0.506        0.506        0.512      -0.007
ref__resacf__lucas__james      0.965         0.948         0.947      0.501        0.513        0.521      -0.008
```

(Gate run separately on 2026-12-14 on key 1 after key 2 hit its daily quota: ~2.85M tokens, seed 42.)

# Period 5: comparison on the real period-5 holdout

AUC: how easily a judge tells real from synthetic (0.5 = indistinguishable; lower is better). Privacy: share of MOSTLY AI qa seeds passing dcr_share <= 0.519 and nndr_ratio >= 0.54.

| arm | local judge AUC | + referee features | TabPFN judge AUC | MOSTLY AI accuracy | dcr_share | privacy |
|---|---|---|---|---|---|---|
| tree, no steering | 0.952 | 0.991 | 1.000 | 0.890 | 0.518 | 50% |
| merged steering | 0.680 | 0.723 | 0.784 | 0.906 | 0.514 | 100% |
| defender's PR | 0.617 | 0.650 | 0.717 | 0.906 | 0.516 | 100% |

- tree, no steering -> merged steering: local judge -0.272, TabPFN judge -0.216, accuracy +0.016
- merged steering -> defender's PR: local judge -0.064, TabPFN judge -0.067, accuracy +0.000

## Autofit (adversary)

| session | baseline AUC | best AUC | best experiment |
|---|---|---|---|
| fidelity (66f3f9) | 0.786 | 0.803 | eta_john_only: 024 with eta^2 only for john (7 columns); ablation: alice-only eta (028) did not help, test whether john carries the eta gain |
| drift (4385b7) | 0.509 | 0.516 | portfolio_combo: Portfolio: combination of the probes that beat the baseline (portfolio_preprocess + portfolio_autocat). |

## CI gate (train-only split): PASS

Details: `gate.md`; defender's PR body: `pr.md`.

(Comparison run separately on key 1: 1.54M tokens.)

## Diff

```diff
--- a/steering.toml	2026-12-11 16:37:30.539815037 +0100
+++ b/steering.toml	2026-12-14 13:02:23.964387892 +0100
@@ -5,7 +5,7 @@
 
 [meta]
 # last completed period whose findings this config answers; CI validates on train_1..period only
-period = 4
+period = 5
 # Only findings seen in more than one Autofit session are used: the agent explores differently each
 # session (P1's top feature, residual persistence 0.884, was not rebuilt in P2), so single-session
 # findings are weaker evidence. Superseded P1-only mapping (9 features): docs/day3-autofit-theory.md.
@@ -202,6 +202,19 @@
 step = true
 source = "train-only P4: step acf lag4 real -0.31 vs current -0.07"
 
+[[referee]]
+template = "acf"
+col = "david"
+k = 4
+step = true
+source = "train-only P4: step acf lag4 real -0.28 vs current -0.08; P5 66f3f9 step diffs (twin of james k4)"
+
+[[referee]]
+template = "cat_eta"
+col = "mike"
+cat = "john"
+source = "66f3f9 029_eta_john_only 0.8027 (+0.016 over baseline 0.786; drift 4385b7 best 0.516); 03de87 010_cat_num_eta (P4)"
+
 # --- Target transforms: what the transition tree predicts (mechanism change, nogan_synth.steer.target_transforms).
 # Leaf draws put noise on the level each step; predicting the step change keeps persistence/co-movement.
 
@@ -244,5 +257,8 @@
 [generator]
 engine = "tabpfn"
 length_feature = true
-reason = "CI gate (seed 42, period 4 train-only): local judge 0.935 -> 0.759, TabPFN judge 0.997 -> 0.832, accuracy 0.906 -> 0.918, privacy pass, vs the merged tree steering."
-source = "day3/steering_validate_tabpfn.log; docs/day3-decisions.md 2026-12-11"
+# P5: lags 3 -> 4. Step acf at lag k needs levels t-k and t-k-1; with lags 1-3 the model cannot see the step
+# 3 back, so the strongest real step reversal (james lag-3 step acf -0.53) is out of reach.
+lags = 4
+reason = "CI gate (seed 42, period 4 train-only): local judge 0.935 -> 0.759, TabPFN judge 0.997 -> 0.832, accuracy 0.906 -> 0.918, privacy pass, vs the merged tree steering. P5 lags = 4: step-difference findings repeat (04cc68 positional_diffs, 66f3f9 009/012 step diffs) and the P4 gate showed TabPFN regress on james lag-3 step reversal (0.509 -> 0.594)."
+source = "day3/steering_validate_tabpfn.log; docs/day3-decisions.md 2026-12-11; P5 66f3f9 009_step_diffs 0.7906, 012_diffs_second_order 0.7915"
diff -ruN -x __pycache__ -x '*.pyc' -x training-logs a/docs/day3-decisions.md b/docs/day3-decisions.md
--- a/docs/day3-decisions.md	2026-12-11 18:00:59.866881809 +0100
+++ b/docs/day3-decisions.md	2026-12-14 13:12:36.532916579 +0100
@@ -491,3 +491,16 @@
 #18 (cross-column level correlation), #19 (step-change correlation); #15 found mike's -1 sentinel (961 cells).
 James lag-3 step reversal still not named. All three 10-experiment sessions had their best at #8–#10 (budget-bound).
 Idea log: `docs/autofit-ideas.md` (new repo), generated by `scripts/autofit_ideas.py`.
+
+## Period 5 (defender, 2026-12-14)
+
+Adversary (measured, reports in `day3/loop/p5/`): fidelity `66f3f9` baseline 0.7863, best 0.8027
+`029_eta_john_only` (eta² of numerics by john), ensemble 0.8044; step diffs 0.7906–0.7915, cross-source level
+corr 0.7959. Drift `4385b7` 0.491–0.516 (baseline 0.5093) — no fidelity finding is drift. Repeated findings: step
+diffs (04cc68, 66f3f9), cat→num eta (03de87, 66f3f9), cross-source corr (04cc68, 66f3f9).
+Change: `[generator] lags = 4` (structural: step acf at lag 3 needs level t−4; real train-only james −0.527,
+david −0.430), referees acf david k4 step and cat_eta mike|john, `[meta] period = 5`. Effect on eta²/corr: conjectured.
+Found: `steering_diagnose.py` ignores `[generator]`, so its P5 pairs table (`day3/diag_pairs_steering_p5.csv`) is the
+tree engine, not the TabPFN base — human fix needed (outside defender paths).
+Gate: **not run to completion** — TabPFN API HTTP 429 (daily 5M limit) in the control arm; no arm cached, no numbers.
+Tests 42 pass. Re-run the seed-42 gate after 2026-12-15 00:00 UTC before any merge.

```
