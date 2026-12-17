## Steering validation — `steering.toml` (period 4, train-only split, fit 4000 / val 4000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 19 referee features)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.9380  0.0017    0.9048     0.5030      0.9715           1.0
steered  0.9979  0.0002    0.7754     0.4883      2.3543           1.0
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ❌ AUC gain (control - steered) -0.0599 > 0.0000
- ❌ TabPFN referee gain 0.9970 -> 0.9999 (-0.0029) > 0

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.508         3.209         3.218      0.506        0.507        0.510      -0.003
ref__acf2__david              -0.273        -0.164        -0.180      0.502        0.563        0.560       0.003
ref__acf2__james              -0.282        -0.174        -0.206      0.501        0.562        0.552       0.010
ref__acf3__david              -0.472        -0.353        -0.388      0.514        0.565        0.555       0.010
ref__acf3__james              -0.542        -0.417        -0.477      0.519        0.577        0.556       0.021
ref__constfrac__sarah          0.667         0.613         0.620      0.507        0.575        0.572       0.003
ref__corr__david__james       -0.705        -0.704        -0.699      0.519        0.539        0.552      -0.013
ref__corr__james__mary         0.306         0.175         0.116      0.505        0.583        0.555       0.029
ref__dacf3__david             -0.298        -0.318        -0.300      0.511        0.507        0.503       0.004
ref__dacf3__james             -0.424        -0.424        -0.405      0.516        0.505        0.513      -0.008
ref__dacf4__james             -0.233        -0.010        -0.149      0.509        0.580        0.530       0.050
ref__dcorr__jacob__mary        0.615         0.347         0.617      0.506        0.550        0.502       0.048
ref__dcorr__james__lucas       0.931         0.921         0.895      0.506        0.521        0.560      -0.039
ref__dcorr__james__mike       -0.240        -0.074        -0.196      0.511        0.609        0.526       0.083
ref__dcorr__lucas__mike       -0.225        -0.065        -0.185      0.509        0.606        0.526       0.080
ref__eta__lucas__john          0.463         0.558         0.579      0.508        0.588        0.608      -0.020
ref__nmissing__sarah           1.233         1.105         1.057      0.506        0.624        0.620       0.004
ref__resacf__james__lucas      0.937         0.922         0.898      0.509        0.504        0.503       0.001
ref__resacf__lucas__james      0.966         0.951         0.923      0.502        0.523        0.550      -0.026
```
