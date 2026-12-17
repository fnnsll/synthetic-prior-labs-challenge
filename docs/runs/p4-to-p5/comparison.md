# Period 5: comparison on the real period-5 holdout

AUC: how easily a judge tells real from synthetic (0.5 = indistinguishable; lower is better). Privacy: share of MOSTLY AI qa seeds passing dcr_share <= 0.519 and nndr_ratio >= 0.54.

| arm | local judge AUC | + referee features | TabPFN judge AUC | MOSTLY AI accuracy | dcr_share | privacy |
|---|---|---|---|---|---|---|
| tree, no steering | 0.952 | 0.991 | 1.000 | 0.890 | 0.518 | 50% |
| merged steering | 0.680 | 0.723 | 0.784 | 0.906 | 0.514 | 100% |
| defender's PR | 0.617 | 0.650 | 0.717 | 0.906 | 0.516 | 100% |

- tree, no steering -> merged steering: local judge -0.272, TabPFN judge -0.216, accuracy +0.016
- merged steering -> defender's PR: local judge -0.064, TabPFN judge -0.067, accuracy +0.000

## Autofit (adversary)

| session | baseline AUC | best AUC | best experiment |
|---|---|---|---|
| fidelity (66f3f9) | 0.786 | 0.803 | eta_john_only: 024 with eta^2 only for john (7 columns); ablation: alice-only eta (028) did not help, test whether john carries the eta gain |
| drift (4385b7) | 0.509 | 0.516 | portfolio_combo: Portfolio: combination of the probes that beat the baseline (portfolio_preprocess + portfolio_autocat). |

## CI gate (train-only split): PASS

Details: `gate.md`; defender's PR body: `pr.md`.
