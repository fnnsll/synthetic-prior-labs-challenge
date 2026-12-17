# steer: condition the tree on group length

## Finding
Diagnosis of the late-step drift (train-only split): group length predicts content from step 0. Step-0 TVD between
long (≥ 8) and short (≤ 6) groups: james 0.72, emily 0.69, lucas 0.61, mike 0.40, against 0.02–0.08 for a random
split. The generator drew content blind to the length it had already drawn.

## Change
`[generator] engine = "tree", length_feature = true`: the first-row tree draws the length jointly with row 0 (a
real length from a leaf); every transition tree sees it. `sequential.py` + tests.

## Evidence
Raw generation, mean TVD vs val at steps 8–9: 0.140 → 0.115 (floor 0.114); earlier steps unchanged.

**Outcome:** gate PASS (3 seeds, local): judge 0.929 → 0.919, and the first change to raise accuracy (0.907 → 0.912).
Superseded by PR 04.

## CI gate output (verbatim, `scripts/steering_validate.py`)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.9289  0.0016    0.9068      0.503      0.7424           1.0
steered  0.9188  0.0028    0.9121      0.507      1.5771           1.0
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.0101 > 0.0000
- ✅ accuracy 0.9068 -> 0.9121, drop <= 0.005

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.508         3.185         3.291      0.506        0.507        0.505       0.002
ref__acf2__david              -0.273        -0.165        -0.169      0.502        0.563        0.560       0.004
ref__acf2__james              -0.282        -0.175        -0.181      0.501        0.560        0.556       0.004
ref__acf3__david              -0.472        -0.350        -0.358      0.514        0.570        0.566       0.004
ref__acf3__james              -0.542        -0.415        -0.419      0.519        0.579        0.574       0.005
ref__constfrac__sarah          0.667         0.615         0.613      0.507        0.574        0.574       0.000
ref__corr__david__james       -0.705        -0.700        -0.694      0.519        0.542        0.549      -0.007
ref__dacf3__david             -0.298        -0.310        -0.316      0.511        0.501        0.506      -0.004
ref__dacf3__james             -0.424        -0.425        -0.436      0.516        0.504        0.502       0.002
ref__dcorr__james__lucas       0.931         0.920         0.915      0.506        0.521        0.525      -0.003
ref__nmissing__sarah           1.233         1.112         1.112      0.506        0.624        0.622       0.002
ref__resacf__james__lucas      0.937         0.923         0.922      0.509        0.506        0.503       0.002
ref__resacf__lucas__james      0.966         0.953         0.950      0.502        0.520        0.531      -0.011
```
