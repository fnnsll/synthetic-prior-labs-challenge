# Day 3 design: Autofit as the adversary of an evolving synthesizer

Current design (2026-12-10). History, retractions and measurements behind each choice:
`docs/day3-autofit-theory.md`. Data prep: `scripts/day3_prep.py`.

## The adversarial framing

A synthesizer and a discriminator play opposite sides. The synthesizer tries to produce groups that
cannot be told apart from real ones; Autofit's agent tries to tell them apart, writing features
until TabPFN-4 separates the two. Autofit "wins" when its AUC is high — and every win names a
weakness of the synthesizer. We feed those weaknesses back as steering, so the next day's
synthesizer has to beat a sharper adversary.

For the game to be fair, the adversary must only ever be asked one question:
**can you tell synthetic data from real data of the same period?**
Every design choice below protects that question from contamination.

## What changed, and why

| earlier design | problem | now |
|---|---|---|
| fixed holdout reused every night | steering tunes the synth to the holdout; it stops being an independent test | a fresh holdout every day, used once |
| test on tomorrow's batch (test-then-train) | synth(n−1) vs real(n) = synth error **+ drift**; a perfect synthesizer reproduces its training period, it cannot know tomorrow | holdout from the **same day** as the newest training data |
| hold out the future | under drift, the future is a different distribution: the adversary wins on drift, not on synth error | time stays constant between train and test |

The adversary must not be given a free win. Drift is a free win: real data from a later period is
distinguishable from earlier data whatever the synthesizer does. Testing against the future would
reward Autofit for detecting drift and blame the synthesizer for it.

## Schedule

20,000 groups, 5 days of 4,000 groups (time order = file order, or a seeded shuffle as control).
Each day is split at random 50/50 into `train_k` and `hold_k` (2,000 groups each).

| day | train (cumulative arm) | hold (same day) |
|---|---|---|
| 1 | train_1 (2k) | hold_1 |
| 2 | train_1..2 (4k) | hold_2 |
| 3 | train_1..3 (6k) | hold_3 |
| 4 | train_1..4 (8k) | hold_4 |
| 5 | train_1..5 (10k) | hold_5 |

Holdouts never enter training: all 20k groups are used, 10k train / 10k test.
2k vs 2k gives AUC standard error ≈ 0.009 (Hanley–McNeil at AUC ≈ 0.6).

## The three contests each day

1. **Fidelity (the main game):** `hold_k` (real) vs synth(k). Autofit plays this on the steered arm;
   its winning features become steering for day k+1.
2. **Drift (real vs real):** `hold_k` vs `hold_{k-1}`. Has the world moved? Features that win here are
   drift, not synth error, and must **not** be used to steer the synthesizer; they inform the window
   instead (cumulative vs sliding).
3. **Null (day 1):** `hold_1` vs `train_1`, two random halves of the same day: true AUC = 0.5. Whatever
   Autofit reports here is the optimism of its own feature search — the **noise floor**. A fidelity AUC
   only counts as a real gap if it clears this floor.

Separating 1 and 2 is the point: a feature that wins in both is drift; a feature that wins only in
fidelity is synthesizer error and is a steering target.

## Arms

- **control:** plain `SequentialAutoregressiveSynthesizer`, cumulative training, never steered.
- **sliding:** same, trained on `train_k` only (one day). Tracks drift faster, less data.
- **steered:** cumulative + steering from day k−1 Autofit findings (day 1 steered == control).

A fixed **referee** (plain TabPFN-4, no agent, `scripts/day3_referee.py`) scores every arm with the same
features each day: baseline features + Autofit's features frozen from earlier days. Same judge for all
arms, so differences are the arms', not the agent's run-to-run variation.

## Branches

- **shuffled** (default): days i.i.d. → isolates synthesizer error and steering gain.
- **file order** (`--order file`): the file is in regime blocks → natural drift (real-vs-real AUC 0.94 on
  a local proxy), no ground truth.
- **injected drift — DEFERRED (user, 2026-12-10): not built or run for now.** Code stays (`--drift`). Days 4–5, shuffled; known ground truth — `emily` A0→A1 recode (15%/30%)
  and `lucas` order reversal in 25%/50% of groups. Applied to the whole day, train and hold halves alike.
  Measured day-5 holdout: emily A0 0.198→0.141, A1 0.208→0.265; lucas diff/sd −0.171→0.005; lucas mean
  unchanged (2.3632). Tests whether the drift contest names the right columns, including a pure
  sequence change no marginal check can see.

## What we want the adversary to give us

1. **Steered fidelity AUC falls, control stays flat**, both on fresh same-day holdouts, with the noise
   floor marked.
2. **A changing list of giveaways:** crude ones fixed first, subtler ones surfacing; fixed giveaways do
   not return on later fresh holdouts.
3. **Findings mapped to fixes**, weakest to strongest: subset selection on flagged statistics → leaf size →
   Autofit features become conditioning inputs of the generator (the synthesizer learns the structure,
   not just its histogram).
4. **A sharper judge:** the referee with frozen Autofit features catches more on the control arm.
5. **Privacy holds:** DCR share ≈ 0.5 alongside every fidelity gain (copying is the cheap way to beat a
   discriminator; it does not count).
6. **Drift kept out of steering;** drift findings drive the window choice instead.
7. **If steering fails, the giveaways say why** (e.g. multi-step sequence structure a lag-1 model
   cannot produce) — that is a model-change finding, reported as such.

## Not built yet

- steered arm and its steering mechanism (needs day-1 Autofit findings)
- privacy (DCR) check per day
- referee runs on the new tables; budget re-quote for the 5-day schedule

## Automation: attacker → defender → PR (user decision 2026-12-10)
- **Periods, not days.** A "day" is an artificial cut of 4,000 groups (2k train / 2k hold). In production
  it is any period: a month of data, N events. Period size and train/hold ratio are parameters; leaf size
  already scales with training rows; AUC noise scales with holdout size (SE ≈ 0.009 at 2k vs 2k).
- **Steering = a config file in the repo** (history-feature templates + columns + reasons). The synthesizer
  reads it at the start of each period; the period's results record the config commit it ran with.
- **Defender** (LLM mapper, option 2): reads the period's Autofit report + best pipeline code, proposes a
  config change, validates it on a split of *training* data (never hold_k), auto-rejects on privacy fail
  or worse internal fidelity, and opens a **PR** with the evidence (giveaway AUCs, internal validation,
  privacy). Findings that fit no template are flagged "uncovered" in the PR for a human.
- **Merge = approval.** The next period uses whatever config is merged when it starts; an unmerged PR
  means the period runs with the previous config (no blocking).
