## Steering validation — `steering.toml` (period 5, train-only split, fit 5000 / val 5000 groups, core post {'pool_mult': 8, 'dedup': False, 'sep_weight': 0.0, 'iterations': 500, 'ref_frac': 0.5, 'target_share': 0.45}, judge + 21 referee features)

```
            auc  auc_sd  accuracy  dcr_share  nndr_ratio  privacy_pass
arm                                                                   
control  0.7637     NaN    0.9246      0.504      0.9105           1.0
steered  0.6888     NaN    0.9289      0.498     54.8880           1.0
```

- ✅ steered privacy pass rate 1.00 >= 0.67
- ✅ AUC gain (control - steered) +0.0749 > 0.0000
- ✅ accuracy 0.9246 -> 0.9289, drop <= 0.005
- ✅ TabPFN referee gain 0.8249 -> 0.7629 (+0.0620) > 0

Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; floor = real fit vs real val):

```
                           real_mean  control_mean  steered_mean  floor_auc  control_auc  steered_auc  steer_gain
feature                                                                                                          
ref__absdiff2__jacob           3.595         3.594         3.604      0.508        0.501        0.502      -0.001
ref__acf2__david              -0.269        -0.159        -0.226      0.505        0.565        0.521       0.043
ref__acf2__james              -0.286        -0.149        -0.234      0.506        0.577        0.526       0.051
ref__acf3__david              -0.480        -0.267        -0.403      0.500        0.615        0.546       0.069
ref__acf3__james              -0.565        -0.269        -0.473      0.506        0.659        0.559       0.100
ref__constfrac__sarah          0.673         0.673         0.671      0.500        0.503        0.502       0.001
ref__corr__david__james       -0.712        -0.738        -0.729      0.504        0.506        0.521      -0.015
ref__corr__james__mary         0.310         0.281         0.282      0.502        0.524        0.526      -0.002
ref__dacf3__david             -0.303        -0.184        -0.326      0.513        0.552        0.512       0.040
ref__dacf3__james             -0.445        -0.244        -0.438      0.504        0.598        0.510       0.088
ref__dacf4__david             -0.160        -0.011        -0.035      0.504        0.552        0.546       0.006
ref__dacf4__james             -0.234         0.012        -0.023      0.503        0.585        0.575       0.010
ref__dcorr__jacob__mary        0.626         0.577         0.573      0.502        0.510        0.514      -0.004
ref__dcorr__james__lucas       0.934         0.923         0.925      0.508        0.519        0.515       0.003
ref__dcorr__james__mike       -0.243        -0.264        -0.249      0.507        0.517        0.506       0.011
ref__dcorr__lucas__mike       -0.229        -0.248        -0.232      0.506        0.515        0.503       0.012
ref__eta__lucas__john          0.466         0.546         0.536      0.506        0.575        0.565       0.010
ref__eta__mike__john           0.428         0.494         0.487      0.508        0.561        0.554       0.007
ref__nmissing__sarah           1.199         1.170         1.198      0.500        0.501        0.501      -0.000
ref__resacf__james__lucas      0.927         0.908         0.908      0.506        0.506        0.512      -0.007
ref__resacf__lucas__james      0.965         0.948         0.947      0.501        0.513        0.521      -0.008
```
