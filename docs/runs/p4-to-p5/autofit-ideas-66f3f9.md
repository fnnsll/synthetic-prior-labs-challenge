## Session `66f3f9` (30 experiments)

| # | experiment | Autofit's description | CV AUC | vs baseline | new best |
|---|---|---|---|---|---|
| 1 | baseline | Baseline, no preprocessing | 0.7863 | +0.0000 |  |
| 2 | portfolio_preprocess | Portfolio: TabPFN-4's first two preprocessing pipelines only (none / safepower), 2 estimators each. | 0.7845 | -0.0018 |  |
| 3 | portfolio_autocat | Portfolio: mark integer code columns as categorical: ['jacob__t0', 'jacob__t3', 'jacob__t4', 'jacob__t5', 'jacob__t8', 'jacob__t9', 'mike__t0', 'mike__t1', 'mike__t2', 'mike__t3', 'mike__t4', 'mike__t5', 'mike__t6', 'mike__t7', 'mike__t8', 'mike__t9', 'seq_len', 'alice__nunique', 'emily__nunique', 'john__nunique']. | 0.7845 | -0.0018 |  |
| 4 | seq_aggregates | Add per-source sequence aggregates (cnt/min/max/first/last/last-first/slope/median for numerics; category fractions and change counts for categoricals), keep raw columns | 0.7849 | -0.0014 |  |
| 5 | aggregates_only | Same aggregates as 004 but drop all 100 per-position raw columns (summaries only) | 0.7554 | -0.0309 |  |
| 6 | raw_positions_only | Keep only the 100 per-position columns + seq_len; drop provided mean/std/diff/nunique summaries to test whether they add anything | 0.7814 | -0.0049 |  |
| 7 | cat_positions_num_aggs | Ablation: keep per-position columns of categoricals (alice/emily/john) but replace numeric per-position columns by their 004 aggregates | 0.7597 | -0.0266 |  |
| 8 | right_aligned | Add right-aligned copies (last 5 steps, indexed from seq_len end) of all 10 sources to the baseline columns, since sequences have 5-10 steps and are left-aligned | 0.7861 | -0.0002 |  |
| 9 | step_diffs | Add per-step differences t_i - t_{i-1} for the 7 numeric sources (63 columns) to the baseline columns | 0.7906 | +0.0043 | yes |
| 10 | diffs_plus_from_start | 009 step diffs plus change from first step t_i - t_0 for the 7 numeric sources (63 more columns) | 0.7871 | +0.0007 |  |
| 11 | diffs_cat_changes | 009 step diffs plus per-step change indicators (value differs from previous step) for categoricals alice/emily/john (27 columns) | 0.7900 | +0.0037 |  |
| 12 | diffs_second_order | 009 step diffs plus second differences (d_i - d_{i-1}) for the 7 numeric sources (56 columns) | 0.7915 | +0.0051 | yes |
| 13 | diff_summaries | 012 plus per-source summaries of step diffs: max rise, max drop, mean /diff/, share of flat steps, direction reversals (35 columns) | 0.7894 | +0.0031 |  |
| 14 | drop_emily | 012 minus all emily columns (positions + nunique): emily codes are near-uniform and look like noise; ablation also tells whether emily drives the label | 0.7898 | +0.0035 |  |
| 15 | poly50 | 012 with native TabPFN POLYNOMIAL_FEATURES=50 to capture same-step cross-source interactions | 0.7896 | +0.0033 |  |
| 16 | no_sign_flip | 012 with random_sign_flip_numericals=False on all 4 default pipelines (signed diffs, skewed sarah) | 0.7906 | +0.0042 |  |
| 17 | cross_source_corr | 012 plus within-sequence Pearson correlation across steps for each pair of the 7 numeric sources (21 columns) | 0.7959 | +0.0095 | yes |
| 18 | corr_plus_diff_corr | 017 plus pairwise correlations of the step differences (co-movement of changes, 21 columns) | 0.7958 | +0.0094 |  |
| 19 | lagged_corr | 017 plus lag-1 cross-correlations corr(a_t, b_{t+1}) for every ordered pair of numeric sources (42 columns) | 0.7933 | +0.0069 |  |
| 20 | corr_first_diffs_only | 017 without the second-order diffs (simplification check): raw + first step diffs + pairwise numeric correlations | 0.7966 | +0.0103 | yes |
| 21 | corr_no_diffs | 020 without step diffs (ablation): baseline columns + pairwise numeric correlations only | 0.7916 | +0.0053 |  |
| 22 | trend_corr | 020 plus per-source correlation with the step index (unit-free trend strength, 7 columns) | 0.7950 | +0.0087 |  |
| 23 | spearman_corr | 020 with Spearman (within-row rank) instead of Pearson pairwise correlations, robust to spikes and plateaus | 0.7942 | +0.0079 |  |
| 24 | num_cat_eta | 020 plus within-sequence correlation ratio eta^2 of each numeric source by each categorical source (alice/emily/john), 21 columns | 0.8014 | +0.0151 | yes |
| 25 | cat_cat_assoc | 024 plus within-sequence association between categorical sources: Cramer's V and joint-change share for alice/emily/john pairs (6 columns) | 0.7996 | +0.0133 |  |
| 26 | jump_switch_corr | 024 plus within-sequence correlation between /numeric step diff/ and categorical switch flag for each numeric x categorical pair (21 columns) | 0.8009 | +0.0146 |  |
| 27 | eta_drop_emily | 024 with emily removed entirely (raw positions, nunique and its 7 eta^2 columns); ablation of the near-uniform categorical | 0.8007 | +0.0144 |  |
| 28 | eta_alice_only | 024 with eta^2 only for alice (7 columns); ablation to locate which categorical drives the eta gain | 0.7952 | +0.0088 |  |
| 29 | eta_john_only | 024 with eta^2 only for john (7 columns); ablation: alice-only eta (028) did not help, test whether john carries the eta gain | 0.8027 | +0.0163 | yes |
| 30 | eta_john_drop_emily | 029 (john-only eta^2) with emily removed entirely (positions + nunique); emily was neutral in 014 and 027 | 0.8026 | +0.0163 |  |

