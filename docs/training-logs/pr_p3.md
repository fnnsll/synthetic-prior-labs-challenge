# steer/p3: reproduce 2–3-step reversal of james/david steps

## Finding
- Adversary: Autofit 5b8f10 on period-3 steered table (baseline 0.9937 → best 0.9950). Best experiment `008_lag2_crosscorr_acf`: lag-2/3 autocorrelation and lag-1 autocorrelation of first differences.
- Defender diagnosis, **train-only split** (periods 1–3 train groups, fit 3000 / val 3000; `scripts/steering_diagnose.py`;
  `day3/pr_p3_diag_trainonly.log`) — step autocorrelation at lags 1–4:

| arm | james | david |
|---|---|---|
| real (val) | 0.19 / −0.35 / −0.57 / −0.31 | 0.10 / −0.33 / −0.44 / −0.29 |
| bare core | −0.10 / −0.04 / −0.05 / −0.03 | −0.18 / −0.07 / −0.08 / −0.03 |
| merged steering | 0.17 / −0.11 / −0.16 / −0.13 | 0.10 / −0.15 / −0.19 / −0.12 |
| this PR | 0.15 / −0.29 / −0.46 / −0.08 | 0.08 / −0.29 / −0.36 / −0.08 |

  Real steps reverse the step taken 2–3 steps earlier; merged steering reproduces about a third of it, this PR most of
  lags 2–3. Lag 4 gets worse (−0.13 → −0.08 vs real −0.31): the next gap.
  (An earlier version of this evidence used the period-3 holdout, which the mandate forbids the defender; retracted.)

## Lever
`[[history]]` (inputs), not `[[target]]`: the step-target transforms already merged are correct; the tree lacks the earlier steps as inputs.

## Mechanism change
- `steer/history_features.py`: `Delta` gains `k` — the change k steps back, `col[t-k] - col[t-k-1]`. `k=1` keeps the existing behaviour and name.
- `steer/referee_features.py`: `Acf` gains `step=True` — autocorrelation of step changes.
- `steering.toml`: `[meta] period = 3`; `[[history]]` delta k=2, 3 for james and david; `[[referee]]` lag-3 step autocorrelation for james and david (kept as frozen findings).

## Tests
- `test_delta_k_known_values`: exact values for k=1 and k=3, names.
- `test_no_lookahead_and_deterministic[delta-k3]`: no look-ahead for k=3.
- `test_step_acf_known_value`: alternating steps give −1 at lag 1 and +1 at lag 2.
- 35 pass (`tests/steer tests/test_sequential.py tests/test_day3_prep.py tests/test_select_dcr_balanced.py`).

## CI (local run; control = merged steering, `--base`)
| arm | judge AUC (sd) | accuracy | dcr_share | privacy |
|---|---|---|---|---|
| merged | 0.9388 (0.0033) | 0.8974 | 0.503 | 3/3 |
| this PR | **0.9269** (0.0021) | 0.8990 | 0.499 | 3/3 |

Per finding: james lag-3 step acf 0.632 → 0.514, david 0.578 → 0.507 (floor ≤ 0.52); james acf2/acf3 0.684/0.707 → 0.574/0.587.
Regression to watch: david–james level correlation 0.521 → 0.555.

## Not addressed (named for the next PR)
Per-block TabPFN diagnostic on period 3: mike 0.80 (no referee feature, never flagged by Autofit), john 0.66 / alice 0.64 (categorical; TabPFN ≫ HistGB), sarah 0.78.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
