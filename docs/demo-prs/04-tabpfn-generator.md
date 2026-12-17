# steer: switch the generator to TabPFN, with the length input

## Findings
Tree levers had stopped moving the multi-lag and joint findings (TabPFN judge ≥ 0.99 every period). A pure TabPFN
generator (one classifier per column, lags 1–3, step, earlier columns; `src/nogan_synth/tabpfn_seq.py`) beat the tree
on both judges at once (local 0.937 → 0.854, TabPFN 0.997 → 0.961) but lost accuracy (0.905 → 0.891). Cause found
without API calls (random-forest stand-in): length-blind generation drifts at steps ≥ 5 (TVD 0.09 vs floor 0.054);
the length input brings it to 0.056. Tried and dropped: late-step weighting (seed noise), prior-shift correction
(single-column score 0.9472 → 0.9474).

## Change
`[generator] engine = "tabpfn", length_feature = true`. History and target entries are tree levers and are ignored
under this engine; all 19 referee findings keep judging.

## Evidence (period-4 train-only split, seed 42; ~1.4M TabPFN tokens)
Local judge 0.935 → 0.759, TabPFN judge 0.997 → 0.832, accuracy 0.906 → 0.918, privacy pass.

**Outcome:** became the day-5 base. On the real period-5 holdout: TabPFN judge 0.784, accuracy 0.906 (README).
Caveat: one seed; the mandate asks for seeds 7 and 11 before a merge.

## CI gate output (verbatim, `scripts/steering_validate.py`)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.9349     NaN    0.9061      0.508      0.7397           1.0
steered  0.7591     NaN    0.9176      0.505      1.2614           1.0
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.1759 > 0.0000
- ✅ accuracy 0.9061 -> 0.9176, drop <= 0.005
- ✅ TabPFN referee gain 0.9966 -> 0.8324 (+0.1642) > 0

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.508         3.257         3.928      0.506        0.502        0.518      -0.016
ref__acf2__david              -0.273        -0.176        -0.164      0.502        0.555        0.563      -0.009
ref__acf2__james              -0.282        -0.179        -0.148      0.501        0.559        0.576      -0.018
ref__acf3__david              -0.472        -0.375        -0.260      0.514        0.558        0.611      -0.054
ref__acf3__james              -0.542        -0.429        -0.271      0.519        0.572        0.643      -0.071
ref__constfrac__sarah          0.667         0.620         0.693      0.507        0.571        0.513       0.058
ref__corr__david__james       -0.705        -0.707        -0.739      0.519        0.541        0.506       0.035
ref__dacf3__david             -0.298        -0.318        -0.181      0.511        0.506        0.554      -0.048
ref__dacf3__james             -0.424        -0.416        -0.227      0.516        0.509        0.594      -0.085
ref__dcorr__james__lucas       0.931         0.925         0.922      0.506        0.520        0.501       0.019
ref__nmissing__sarah           1.233         1.105         0.939      0.506        0.627        0.518       0.109
ref__resacf__james__lucas      0.937         0.923         0.914      0.509        0.504        0.508      -0.004
ref__resacf__lucas__james      0.966         0.952         0.945      0.502        0.521        0.512       0.009
```
