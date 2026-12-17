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
