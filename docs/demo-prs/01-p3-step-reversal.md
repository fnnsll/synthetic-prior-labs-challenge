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

**Outcome:** merged (simulated). On the period-3 holdout: local judge 0.956 → 0.902, accuracy 0.893 → 0.885.

## CI gate output (verbatim, `scripts/steering_validate.py`)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.9388  0.0033    0.8974     0.5027      0.7846           1.0
steered  0.9269  0.0021    0.8990     0.4990      0.6490           1.0
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.0118 > 0.0000

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.577         3.263         3.202      0.502        0.508        0.513      -0.005
ref__acf2__david              -0.281        -0.038        -0.146      0.510        0.639        0.579       0.060
ref__acf2__james              -0.287         0.045        -0.156      0.502        0.684        0.574       0.110
ref__acf3__david              -0.475        -0.188        -0.350      0.505        0.643        0.569       0.073
ref__acf3__james              -0.562        -0.130        -0.408      0.501        0.707        0.587       0.121
ref__constfrac__sarah          0.668         0.603         0.602      0.505        0.581        0.582      -0.001
ref__corr__david__james       -0.711        -0.722        -0.695      0.506        0.521        0.555      -0.034
ref__dacf3__david             -0.311        -0.146        -0.305      0.502        0.578        0.507       0.072
ref__dacf3__james             -0.442        -0.163        -0.431      0.504        0.632        0.514       0.118
ref__dcorr__james__lucas       0.934         0.915         0.916      0.504        0.535        0.537      -0.002
ref__nmissing__sarah           1.195         1.188         1.196      0.506        0.629        0.633      -0.004
ref__resacf__james__lucas      0.936         0.912         0.919      0.510        0.503        0.505      -0.002
ref__resacf__lucas__james      0.966         0.948         0.951      0.516        0.538        0.538      -0.000
```
