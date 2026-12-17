# Notes: what we learned running the loop

Conclusions from periods 3–5, each with its evidence. Measured unless marked otherwise. Details and every correction:
[`day3-decisions.md`](day3-decisions.md).

## 1. Steering a weak generator gives steady but capped gains

- Steering the tree generator (PRs 01–02) lowered the local judge on the real holdout, from 0.95 to 0.87. It fixed
  each finding it targeted; James's lag-3 step reversal reached the noise floor (0.509).
- The strongest judge barely moved: TabPFN 0.9996 → 0.990. Accuracy fell by about 0.01.
- Reading: the model class sets the ceiling. Feature-level steering fixes what the weaker judge sees, and that's all.

## 2. The loop's biggest gain was a diagnosis, not a tweak

- Tracing late-step drift found a structural cause: **group length predicts content from step 0**. For James, Emily
  and Lucas, step-0 TVD between long and short groups is 0.61–0.72, against about 0.05 for a random split. Both
  generators ignored the length they had already drawn.
  ([PR 03](demo-prs/03-tree-length.md))
- Conditioning on length plus switching to TabPFN ([PR 04](demo-prs/04-tabpfn-generator.md)) moved every judge and
  raised accuracy. On the period-5 holdout: TabPFN judge 0.990 → 0.784, accuracy 0.881 → 0.906. Autofit's baseline
  went 0.990 → 0.786.
- **It isn't calibration.** A prior-shift correction did nothing (single-column accuracy 0.9472 → 0.9474), and neither
  did late-step weighting.
- A cheap local stand-in found the cause without API calls: a random forest reproduced TabPFN's drift pattern, so
  each candidate fix could be tested for free first.

## 3. Steering still has work on the stronger generator

- TabPFN + length fixes findings the tree never did; Sarah's missing count goes 0.627 → 0.518.
- It regresses on the multi-step dynamics the tree steering had fixed: James's lag-3 step reversal goes
  0.509 → 0.594, and his lag-3 autocorrelation 0.572 → 0.643 (period-4 training split, floor about 0.51).
- Frozen findings (`[[referee]]`) carry over between generators, which is what exposed the regression. The next PR
  has a concrete target, for example longer lags or step inputs for the TabPFN generator.
- **Was untested, now measured for one step (below):** whether steering gains on the stronger generator are smaller than on the tree.
- **Retracted:** an earlier claim that steering matters less on the stronger generator because Autofit finds nothing.
  Autofit's increment was just as small on the tree (+0.003 on day 4).

- **Measured since (day 4 → 5 simulated PR, `runs/p4-to-p5/`):** the defender set the TabPFN generator's `lags = 4`.
  Gate PASS (seed 42, training split): local 0.764 → 0.689, TabPFN 0.825 → 0.763, accuracy 0.925 → 0.929. James's
  lag-3 step reversal 0.598 → 0.510. Holdout: TabPFN judge 0.784 → 0.717, local 0.680 → 0.617, accuracy 0.906 both.
  So steering did move the stronger generator by about as much as PR 01 moved the tree. One synthesis seed.
  Not fixed: the category effect (mike by john's category, 0.561 → 0.554), Autofit's top finding at 30 experiments.

## 4. Autofit is budget-bound: more experiments surface more

- All three 10-experiment fidelity sessions found their best idea at the end: #8, #10 and #9 of 10.
- Continuing day 5's session by 10 more experiments, with no hint:
  - best rose from +0.0054 to +0.0099 over baseline, with three new bests (#16, #18, #19);
  - it named findings the first 10 missed: timing of Sarah's non-zero events, co-movement across all 21 numeric
    pairs, and Mike's `-1` "not recorded" code;
  - it cost about 1.05M TabPFN tokens and $0.92 of Claude.
- It still didn't name James's lag-3 step reversal. More experiments widen the search but don't guarantee a specific
  statistic appears.
- Gains stay within about one standard error at 4,000 rows. Autofit's value is **naming families of findings**,
  which the defender's train-only checks then measure. Its baseline AUC is the best one-number summary of how hard
  the synthetic data is to detect.
- A fresh 30-experiment session on the same table reached +0.016 (#29, numeric columns explained by John's category),
  with new bests at #9, #12, #17, #20, #24, #29.
- **Rule:** when a session's best comes in its last few experiments, continue it (`autofit continue -s <id> -n 10`)
  before the defender acts. Not yet automated in `scripts/day3_loop.py`.
- Every idea, per session: [`autofit-ideas.md`](autofit-ideas.md).

## 5. The gate needs an accuracy check

- The judges alone passed a change that cost 0.13 accuracy (PR 02, first version) and would have passed TabPFN
  without the length input at −0.014. The gate now also requires MOSTLY AI accuracy to drop by at most 0.005.
- PR 02's first rejection came from a bug: a missing partner value made the step target missing for the rest of the
  group (`jacob` is 80% missing). This is the kind of failure the gate exists to catch.

## 6. Process rules that held up

- **The defender works on training data only.** One early diagnosis used the holdout; it was retracted and redone
  on the training split ([PR 01](demo-prs/01-p3-step-reversal.md)).
- **Report numbers with their noise.** The real-vs-real floor and the seed spread decided several calls. One
  "steering hurts" result turned out to be nondeterminism from a library's global random state.
- **Count tokens.** The free TabPFN tier is 5M a day per key, and a TabPFN-engine arm is about 1.2M. One-seed gates and
  the gate's arm cache made a TabPFN-based period fit in about 6M.

## Open

- Merge or reject the period-5 PR (`runs/p4-to-p5/pr.patch`); next target: the category effect.
- `steering_diagnose.py` ignores `[generator]` (found by the defender).
- Autofit ignored `TABPFN_TOKEN_ADVERSARY`; all its usage went to the other key. Cause unknown.
- Run seeds 7 and 11 for PR 04; its gate used one seed.
- Automate the continue rule (§4) in the `adversary` stage.
- `_initial_frame` uses pandas `.first()`, which skips missing values, so row 0 borrows later values. The effect is
  small (jacob row-0 missingness 0.824 vs a true 0.827) and pre-existing.
- `scripts/day3_qa_fast.py` disagrees with the full MOSTLY AI report; deleting it hasn't been decided.
