## Steering validation — `day3/steering_pr_tabpfn.toml` (period 4, train-only split, fit 4000 / val 4000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 13 referee features)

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
