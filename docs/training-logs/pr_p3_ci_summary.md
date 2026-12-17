## Steering validation — `steering.toml` (period 3, train-only split, fit 3000 / val 3000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 13 referee features)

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
