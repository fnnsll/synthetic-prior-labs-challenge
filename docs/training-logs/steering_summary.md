## Steering validation — `steering.toml` (period 2, train-only split, fit 2000 / val 2000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 11 referee features)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.9929  0.0006    0.8844     0.5070      0.8293        0.6667
steered  0.9488  0.0033    0.8815     0.5073      1.1790        1.0000
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.0441 > 0.0000

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.536         3.134         3.347      0.501        0.512        0.506       0.006
ref__acf2__david              -0.264        -0.006        -0.054      0.510        0.661        0.621       0.040
ref__acf2__james              -0.281         0.071         0.016      0.505        0.703        0.665       0.038
ref__acf3__david              -0.482        -0.098        -0.220      0.501        0.700        0.634       0.067
ref__acf3__james              -0.574        -0.037        -0.158      0.508        0.764        0.704       0.060
ref__constfrac__sarah          0.679         0.581         0.569      0.515        0.609        0.620      -0.011
ref__corr__david__james       -0.702        -0.554        -0.730      0.506        0.676        0.515       0.161
ref__dcorr__james__lucas       0.935         0.674         0.915      0.502        0.873        0.519       0.354
ref__nmissing__sarah           1.166         1.235         1.212      0.503        0.664        0.676      -0.012
ref__resacf__james__lucas      0.939         0.727         0.908      0.523        0.854        0.507       0.347
ref__resacf__lucas__james      0.967         0.788         0.940      0.512        0.935        0.524       0.411
```
