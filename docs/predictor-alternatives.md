# Conditional-model alternatives for `AutoregressiveSynthesizer`

Notes from the 2026-09-10 forest experiment: what the per-column conditional
model is actually doing, what else could fill that slot, and what the measured
results were. Nothing here is implemented beyond `predictor="forest"`.

## What the model slot does

`AutoregressiveSynthesizer` factorises the table as `P(x1)·P(x2|x1)·…`. For each
column after the first, a model partitions the already-generated prefix; the
synthetic row is routed to a leaf and one *real* training row from that leaf
supplies the value. The model's own prediction is never used — it only supplies
a neighbourhood. Leaf frequencies therefore approximate `P(y | prefix)`
(for a classifier this equals `predict_proba`; for numerics it keeps the whole
empirical leaf distribution, not just the mean).

Known weaknesses of a single tree here:

- Piecewise-constant: `P(y|x)` is flat inside a leaf, jumps at split edges.
- Splits target class purity / mean shift, not distribution shape.
- At `min_samples_leaf=2` leaves are near-pure, so the estimated conditional is
  0/1 — effectively copying one neighbour. Good accuracy, fails prize privacy.

## Measured: `predictor="forest"` (implemented)

Random forest per column; each synthetic row draws a random tree, then a real
row from that tree's leaf. These are the quantile-regression-forest weights
(Meinshausen 2006): a training row's probability is the average over trees of
1/leaf-size when it shares the row's leaf.

Raw output, no pool/select, vs stage-1 prize holdout, single seed,
20 trees, `max_features=0.5`:

| config | overall | trivariate | AUC | dcr_share | nndr_ratio | qualifies |
|---|---|---|---|---|---|---|
| tree msl=2 (earlier) | 0.980 | — | 0.56 | 0.613 | 0.03 | no |
| tree msl=60 | 0.9741 | 0.9576 | 0.66 | 0.516 | 0.89 | yes |
| forest msl=60 | 0.9730 | 0.9554 | 0.71 | 0.508 | 1.48 | no |
| forest msl=30 | 0.9752 | 0.9590 | 0.67 | 0.515 | 1.17 | no (borderline) |
| forest msl=10 | 0.9786 | 0.9645 | 0.61 | 0.525 | 0.96 | yes |

With `--pool-multiplier 8 --select --select-iterations 2400`, forest rows
averaged over qa seeds 42/1/2:

| config | overall | AUC | dcr_share | nndr per seed | nndr mean |
|---|---|---|---|---|---|
| tree msl=60 (prior best) | 0.9850 | 0.61 | 0.512 | 1.26 (1 seed) | — |
| forest msl=10 | 0.9866 | 0.559 | 0.524 | 0.69 / 0.75 / 0.84 | 0.76 |
| forest msl=15 | 0.9863 | 0.562 | 0.522 | 0.71 / 0.77 / 0.79 | 0.76 |

Qualifying band: dcr_share 0.50–0.53, nndr_ratio 0.77–1.12.

Conclusions:

- Forest averaging lets leaves shrink ~6× while still passing privacy raw;
  at large `msl` it over-smooths and loses to a single tree.
- Best accuracy/realism so far (AUC 0.56 vs tree ~0.61; winner ~0.51), but
  nndr sits *exactly on* the 0.77 floor — borderline, not clearly failing.
- qa seed alone swings nndr by ±0.08 on an identical CSV. Single-seed nndr
  results mean little; the prize averages 6 runs.
- Cost: ~38 min/run, ~4.8GB peak RSS.

## Untried options, in the order worth trying

### 1. Honest (out-of-bag) leaf pools — cheapest, aimed straight at nndr

Pools currently hold the rows the tree was *fit* on, so a synthetic row copies
from rows that helped define its own leaf — which is what drags nearest-neighbour
distances down. Bootstrapping already leaves ~37% of rows out-of-bag per tree;
fill the pool from those only (`sklearn.ensemble._forest._generate_unsampled_indices`).
Athey's "honest forest" idea. ~5 lines in `fit`, free at sample time. Expected to
lift nndr with little accuracy loss.

### 2. ExtraTrees

Drop-in: same `apply` / `estimators_` API, one line. Random split thresholds give
more smoothing and less memorisation than a random forest, and fit faster.
Pairs naturally with (1).

### 3. Pool shrinkage toward the parent node

Mix a leaf's pool with its parent's (empirical-Bayes / m-estimate style). ~10
lines, and gives a continuous privacy knob that does not require growing leaves.

### 4. Gradient boosting (HistGradientBoosting / LightGBM)

Calibrated `predict_proba` for categoricals, but it abandons the sample-from-leaf
property: numerics need binning plus within-bin sampling, so every column type
needs its own scheme. Bigger change, unclear payoff for the current blocker.

### 5. Small autoregressive neural net (~1–20M params)

Same chain rule, but attention/MLP over the prefix instead of tree splits, and a
softmax over a per-column value vocabulary; numerics binned (e.g. quantiles) with
a real value sampled inside the predicted bin. Column order can be randomised per
row (MADE / TabularARGN style) so one model covers every order.

Why it might beat any tree variant *on privacy specifically*: output rows are
recombinations from a smoothed distribution, not copied values, so dcr/nndr tend
to land mid-band rather than scraping the edge. The prize winner used an ARGN
plus the same subset-selection post-processing already ported here.

Costs: binning loses numeric resolution; needs early stopping on a holdout to
avoid memorisation (that replaces `min_samples_leaf` as the privacy knob); a much
larger build. **0.5B params would be badly oversized** — 100k×80 is ~8M tokens,
which a model that size memorises outright.

Local hardware for this: Ryzen 7 8840U, Radeon 780M (`gfx1103`), ROCm 6.3.4
installed, 8GB carved VRAM + ~11.9GB GTT. Needs the torch ROCm 6.3 wheel (the
project currently pins `2.7.0+cu126`, CUDA-only) and `HSA_OVERRIDE_GFX_VERSION=11.0.0`,
since gfx1103 is not officially supported. No FlashAttention — use plain
`scaled_dot_product_attention`; prefer fp32/bf16 over fp16. CPU fallback is
tens of minutes for a ~5M-param model, so the GPU is a nice-to-have.

## Running long benchmarks here

Background tasks get killed by the harness memory watchdog even at ~4–5GB peak
while >7GB stays free. Use a capped systemd unit instead:

```bash
systemd-run --user --unit=bench --collect -p MemoryMax=8G -p MemorySwapMax=0 bash bench.sh
```

Also pass `python -u`, or a killed run leaves an empty log.
