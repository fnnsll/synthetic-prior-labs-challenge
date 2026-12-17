# Demo PRs from the training run

Four steering PRs the defender process produced while the loop was being built (periods 3–5). They were simulated:
reviewed and merged by copying `steering.toml`, not through GitHub. Each holds the findings, the change, the evidence
(on training data only) and the CI gate's verbatim output.

| PR | lever | gate (train-only split) | outcome |
|---|---|---|---|
| [01 p3 step reversal](01-p3-step-reversal.md) | `[[history]]` lag-2/3 steps (tree) | PASS: judge 0.939 → 0.927 | merged |
| [02 p4 co-movement](02-p4-co-movement.md) | `[[target]]` step co-movement (tree) | first REJECTED (accuracy 0.905 → 0.775), fixed, then PASS: 0.937 → 0.932 | merged: day-4 base |
| [03 tree length](03-tree-length.md) | `[generator]` tree + length | PASS: 0.929 → 0.919, accuracy +0.005 | superseded by 04 |
| [04 TabPFN generator](04-tabpfn-generator.md) | `[generator]` TabPFN + length | PASS: 0.935 → 0.759, TabPFN judge 0.997 → 0.832, accuracy +0.012 | merged: day-5 base |

Gate judges differ between rows (13 vs 19 referee features), so compare within a row, not across rows.
