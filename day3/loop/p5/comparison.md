# Period 5: comparison on the real period-5 holdout

AUC: how easily a judge tells real from synthetic (0.5 = indistinguishable; lower is better). Privacy: share of MOSTLY AI qa seeds passing dcr_share <= 0.519 and nndr_ratio >= 0.54.

| arm | local judge AUC | + referee features | TabPFN judge AUC | MOSTLY AI accuracy | dcr_share | privacy |
|---|---|---|---|---|---|---|
| tree, no steering | 0.952 | 0.991 | 1.000 | 0.890 | 0.518 | 50% |
| day 4 merged: tree + PRs 01–02 | 0.866 | 0.884 | 0.990 | 0.881 | 0.510 | 100% |
| day 5 merged: TabPFN + length | 0.680 | 0.727 | 0.784 | 0.906 | 0.514 | 100% |

- tree, no steering -> day 4 merged: tree + PRs 01–02: local judge -0.087, TabPFN judge -0.009, accuracy -0.009
- day 4 merged: tree + PRs 01–02 -> day 5 merged: TabPFN + length: local judge -0.185, TabPFN judge -0.207, accuracy +0.025

## Autofit (adversary)

| session | baseline AUC | best AUC | best experiment |
|---|---|---|---|
| fidelity (04cc68) | 0.786 | 0.792 | positional_diffs: per-position step changes t(i+1)-t(i) for the 7 numeric columns |
| drift (5afa4c) | 0.509 | 0.517 | record_consistency: within-row outlier and consistency features; Autofit: within noise (SE ~0.009), no drift |

Continued by 10 more experiments (no hint): best 0.796 (#19 `diff_corr`), ensemble 0.799; new families: timing of
sarah's non-zero events, cross-column co-movement, mike `-1` sentinel. Log: `docs/autofit-ideas.md`.

## CI gate (train-only split): PASS

The day 4 → day 5 change is demo PR 04 (`docs/demo-prs/04-tabpfn-generator.md`), gated on the period-4 train-only split. For reference, day 4's Autofit fidelity session (`03de87`, against the tree steering) had baseline 0.990, best 0.993.

This example was assembled from the stages run during development (prep, adversary, judge, plus the day-4 arm built afterwards for this comparison); the defend and gate stages for period 5 were not run.
