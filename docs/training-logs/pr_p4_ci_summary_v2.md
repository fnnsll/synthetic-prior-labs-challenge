## Steering validation — `steering.toml` (period 4, train-only split, fit 4000 / val 4000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 19 referee features)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.9371  0.0005    0.9070     0.5047      0.5554        0.6667
steered  0.9324  0.0008    0.9028     0.5040      0.9717        1.0000
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.0047 > 0.0000

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.508         3.179         3.196      0.506        0.506        0.507      -0.001
ref__acf2__david              -0.273        -0.163        -0.186      0.502        0.564        0.553       0.011
ref__acf2__james              -0.282        -0.174        -0.204      0.501        0.561        0.549       0.012
ref__acf3__david              -0.472        -0.346        -0.391      0.514        0.570        0.550       0.020
ref__acf3__james              -0.542        -0.413        -0.472      0.519        0.579        0.552       0.027
ref__constfrac__sarah          0.667         0.617         0.616      0.507        0.573        0.572       0.001
ref__corr__david__james       -0.705        -0.698        -0.698      0.519        0.545        0.549      -0.005
ref__corr__james__mary         0.306         0.167         0.189      0.505        0.588        0.574       0.014
ref__dacf3__david             -0.298        -0.311        -0.315      0.511        0.503        0.504      -0.002
ref__dacf3__james             -0.424        -0.425        -0.420      0.516        0.505        0.505      -0.000
ref__dacf4__james             -0.233        -0.015        -0.142      0.509        0.578        0.533       0.045
ref__dcorr__jacob__mary        0.615         0.341         0.558      0.506        0.548        0.514       0.034
ref__dcorr__james__lucas       0.931         0.921         0.923      0.506        0.522        0.515       0.007
ref__dcorr__james__mike       -0.240        -0.084        -0.192      0.511        0.602        0.526       0.076
ref__dcorr__lucas__mike       -0.225        -0.074        -0.184      0.509        0.600        0.524       0.076
ref__eta__lucas__john          0.463         0.558         0.562      0.508        0.588        0.591      -0.004
ref__nmissing__sarah           1.233         1.102         1.123      0.506        0.624        0.623       0.001
ref__resacf__james__lucas      0.937         0.924         0.924      0.509        0.507        0.504       0.003
ref__resacf__lucas__james      0.966         0.954         0.953      0.502        0.521        0.521       0.000
```
