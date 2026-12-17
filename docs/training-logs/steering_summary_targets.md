## Steering validation — `day3/steering_targets_only.toml` (period 2, train-only split, fit 2000 / val 2000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 11 referee features)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.9932  0.0006    0.8825     0.5077      1.0192        0.6667
steered  0.9519  0.0036    0.8811     0.5047      1.0972        1.0000
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.0413 > 0.0000

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.536         3.118         3.221      0.501        0.516        0.509       0.006
ref__acf2__david              -0.264         0.002        -0.009      0.510        0.665        0.658       0.007
ref__acf2__james              -0.281         0.066         0.070      0.505        0.702        0.701       0.001
ref__acf3__david              -0.482        -0.093        -0.112      0.501        0.700        0.694       0.007
ref__acf3__james              -0.574        -0.047        -0.046      0.508        0.761        0.760       0.001
ref__constfrac__sarah          0.679         0.587         0.582      0.515        0.606        0.610      -0.004
ref__corr__david__james       -0.702        -0.538        -0.693      0.506        0.682        0.560       0.122
ref__dcorr__james__lucas       0.935         0.676         0.924      0.502        0.871        0.516       0.355
ref__nmissing__sarah           1.166         1.219         1.202      0.503        0.663        0.663       0.001
ref__resacf__james__lucas      0.939         0.736         0.916      0.523        0.854        0.504       0.350
ref__resacf__lucas__james      0.967         0.793         0.948      0.512        0.935        0.576       0.358
```
