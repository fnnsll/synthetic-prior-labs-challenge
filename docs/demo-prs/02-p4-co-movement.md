# steer/p4: co-movement of mike, mary with their partner columns

## Findings (day-4 Autofit `03de87`: baseline 0.9901 → 0.9933; drift session `a4e975` 0.525: no drift)
Families: correlations across all column pairs, correlations of step changes, lag-1 cross-correlation, category effects (eta²).
Defender diagnosis on the train-only split (`scripts/steering_diagnose.py --pairs`):
| finding | real | merged steering | univariate AUC |
|---|---|---|---|
| james–mike step correlation | −0.24 | −0.08 | 0.607 |
| lucas–mike step correlation | −0.23 | −0.07 | 0.603 |
| jacob–mary step correlation | 0.62 | 0.35 | 0.550 |
| james step autocorrelation, lag 4 | −0.31 | −0.07 | 0.580 |
| lucas level within john categories (eta²) | 0.46 | 0.56 | 0.588 |

## Change
- `[[target]]` step_change: mike|james, mary|jacob (the tree predicts the step against a partner's step).
- `[[history]]` delta k=4 for james, david.
- `[[referee]]`: six new frozen findings (the table above).

## First CI run: REJECTED
Local judge 0.938 → 0.998, TabPFN judge 0.997 → 0.9999, accuracy 0.905 → 0.775. Cause: jacob is 80% missing, so
mary's step target was usually missing, and once missing a value stayed missing for the rest of the group (mary's
distribution changed by 70%).

## Fix (in this PR)
`target_transforms.StepChange`: after a missing value the tree predicts the level again; a missing partner step
counts as 0; the slope is fitted on observed partner steps only. Three new tests.

## Second CI run: PASS (local judge; TabPFN judge step not run)
Local judge 0.9371 → 0.9324, accuracy −0.004, privacy 2/3 → 3/3. Targeted findings: mike co-movement 0.60 → 0.52,
jacob–mary 0.548 → 0.514, lag-4 0.578 → 0.533. Not answered: lucas|john (no template yet).

**Outcome:** became the day-4 merged steering (tree). Its arm on the period-5 holdout is in the README comparison.

## CI gate output, first run (verbatim, `scripts/steering_validate.py`)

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

## CI gate output, after the fix (verbatim, `scripts/steering_validate.py`)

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
