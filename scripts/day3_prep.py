"""Day 3 (Autofit Track B) data prep. Plan: docs/day3-autofit-theory.md ("Five-day same-period design").

group_id -> 0..19999. Two orders:
    shuffled (default) -- seeded permutation; days are i.i.d. (measured: real-vs-real AUC 0.52)
    file               -- first appearance in the file; the file is in regime blocks, so this is a
                          natural-drift run (measured: real-vs-real AUC 0.94)
Day k (1..5) = groups [4000(k-1), 4000k), split at random 50/50 into train_k and hold_k (2k each).
Holdouts never enter training, so the test is always from the same period as the newest training
data -- never the future (holding out the future would mix drift into the fidelity test).

    .venv/bin/python scripts/day3_prep.py 1                    # shuffled, cumulative arm, day 1
    .venv/bin/python scripts/day3_prep.py 2 --sliding          # train on train_k only
    .venv/bin/python scripts/day3_prep.py 1 --order file       # natural-drift branch
    .venv/bin/python scripts/day3_prep.py 4 --drift            # injected-drift branch (days 4, 5)

Outputs in day3/, suffix "" | "_file" | "_drift", + "_slide" for the sliding arm:
    hold_k.csv, synth_control_k.csv
    disc_control_k.csv  hold_k (is_real=1) vs synth trained on train_1..k, or train_k if sliding (0)
    drift_k.csv         hold_k (is_new=1) vs hold_{k-1} (0); day 1: hold_1 vs train_1, a same-period
                        null comparison (true AUC 0.5) = the discriminator's noise floor
Injected drift (days 4, 5, shuffled order), applied to the whole day (train and hold halves), known
ground truth, values stay on the real grid:
    marginal   -- `emily`: share DRIFT[k][0] of A0 rows recoded to A1
    sequential -- `lucas` (only column with a within-group trend, -0.17 sd/step, measured):
                  row order reversed in share DRIFT[k][1] of groups; marginals untouched
The steered arm (disc_steered_k.csv) is not built yet: its steering is defined by day k-1
Autofit findings (day 1 steered == control).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nogan_synth import (
    SequentialAutoregressiveSynthesizer,
    drop_exact_duplicate_groups,
    select_subset_sequential,
)
from nogan_synth.resample import select_dcr_balanced

GROUP_COL = "group_id"
MAX_LEN = 10  # measured: real groups have 5..10 rows
DAY, DAYS = 4_000, 5  # groups per day (half train, half hold), number of days
ORDER_SEED, SPLIT_SEED = 0, 1
# ponytail: leaf size scales with training rows (flat-data result msl=60 @ 100k rows);
# conjectured transfer to sequential, untuned.
MSL_FRAC = 6e-4
# day -> (emily A0->A1 recode share, lucas-order reversal share); ramp, not a step
DRIFT = {4: (0.15, 0.25), 5: (0.30, 0.50)}


def load_ordered(path: str, order: str = "shuffled") -> pd.DataFrame:
    df = pd.read_csv(path)
    ids = df[GROUP_COL].unique()
    pos = np.arange(len(ids))
    if order == "shuffled":
        pos = np.random.default_rng(ORDER_SEED).permutation(len(ids))
    df[GROUP_COL] = df[GROUP_COL].map(dict(zip(ids, pos)))
    return df


def day_range(k: int, period: int = DAY) -> tuple[int, int]:
    return period * (k - 1), period * k


def is_train_group(n_groups: int, period: int = DAY, train_frac: float = 0.5) -> np.ndarray:
    """Per group id: True = train part of its period, False = hold part. Fixed by SPLIT_SEED."""
    rng = np.random.default_rng(SPLIT_SEED)
    mask = np.zeros(n_groups, dtype=bool)
    for lo in range(0, n_groups, period):
        n = min(period, n_groups - lo)
        mask[lo + rng.permutation(n)[: round(train_frac * n)]] = True
    return mask


def drifted(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    df = df.copy()
    for k, (recode, reverse) in DRIFT.items():
        rng = np.random.default_rng(seed + 100 * k)
        lo, hi = day_range(k)
        in_b = df[GROUP_COL].between(lo, hi - 1)
        a0 = df.index[in_b & (df["emily"] == "A0")]
        df.loc[rng.choice(a0, size=round(recode * len(a0)), replace=False), "emily"] = "A1"
        flip = rng.choice(np.arange(lo, hi), size=round(reverse * (hi - lo)), replace=False)
        for g in flip:
            idx = df.index[df[GROUP_COL] == g]
            df.loc[idx, "lucas"] = df.loc[idx[::-1], "lucas"].to_numpy()
    return df


def wide_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per group: raw positions t0..t9 (NaN-padded) + baseline aggregates.
    Autofit is expected to propose more; these are the floor."""
    cols = [c for c in df.columns if c != GROUP_COL]
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in cols if c not in num]
    g = df.groupby(GROUP_COL, sort=False)

    wide = df.assign(_t=g.cumcount()).pivot(index=GROUP_COL, columns="_t", values=cols)
    wide = wide.reindex(columns=pd.MultiIndex.from_product([cols, range(MAX_LEN)]))
    wide.columns = [f"{c}__t{i}" for c, i in wide.columns]
    wide = wide.infer_objects()  # pivot over mixed dtypes leaves numeric positions as object

    diffs = g[num].diff().assign(**{GROUP_COL: df[GROUP_COL]}).groupby(GROUP_COL, sort=False)
    agg = pd.concat(
        [
            g.size().rename("seq_len"),
            g[num].mean().add_suffix("__mean"),
            g[num].std().add_suffix("__std"),
            diffs.mean().add_suffix("__diff_mean"),
            diffs.std().add_suffix("__diff_std"),
            g[cat].nunique().add_suffix("__nunique"),
        ],
        axis=1,
    )
    return wide.join(agg)


def labelled(pos: pd.DataFrame, neg: pd.DataFrame, label: str, seed: int, referee=()) -> pd.DataFrame:
    """Wide discriminator table; ``referee`` features (frozen findings, nogan_synth.steer) are fit on the
    real (pos) side and appended for both sides."""
    from nogan_synth.steer.referee_features import compute_all

    for f in referee:
        f.fit(pos)

    def side(df, y):
        return wide_features(df).join(compute_all(df, list(referee))).assign(**{label: y})

    out = pd.concat([side(pos, 1), side(neg, 0)], ignore_index=True)
    out.insert(0, GROUP_COL, np.arange(len(out)))  # opaque id; dropped in Autofit/referee
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


# Core post-processing (privacy lever; leaf size alone does not pass the privacy gate, see
# docs/day3-decisions.md). pool_mult > 1: sample a pool and select down to the target.
#   ref_frac > 0: fit on (1 - ref_frac) of the training groups; the rest is an internal reference set
#                 ("holdout" the generator never saw) for select_dcr_balanced (row-level, qa's own
#                 embeddings and column groups). The returned training set is the fit part only.
#   otherwise:    optional exact-copy dedup, then select_subset_sequential with a separation term.
# Default chosen on spent periods 1-2 (docs/day3-decisions.md, D-C.2): dcr_share <= 0.515 in every run.
POST = dict(pool_mult=8, dedup=False, sep_weight=0.0, iterations=500, ref_frac=0.5, target_share=0.45)
REF_SEED = 321


def synth(train: pd.DataFrame, n_groups: int, seed: int, history=(), post=None, targets=(), tabpfn_cols=(),
          engine="tree", engine_kwargs=None):
    """Returns (synthetic groups, min_samples_leaf, the training rows the generator was fit on)."""
    post = {**POST, **(post or {})}
    fit_df, ref_df = train, None
    if post["ref_frac"] > 0:
        ids = train[GROUP_COL].unique()
        ref_ids = np.random.default_rng(REF_SEED).permutation(ids)[: round(post["ref_frac"] * len(ids))]
        is_ref = train[GROUP_COL].isin(set(ref_ids))
        fit_df, ref_df = train[~is_ref], train[is_ref]
    # leaf size from the full training set: fitting on a fraction would otherwise shrink leaves and
    # increase copying (measured: msl 9 -> 5 raised pool dcr_share 0.522 -> 0.535 at period 1)
    msl = max(2, round(MSL_FRAC * len(train)))
    if engine == "tabpfn":  # pure TabPFN generator (src/nogan_synth/tabpfn_seq.py); steering does not apply
        from nogan_synth.tabpfn_seq import SequentialTabPFNSynthesizer

        s = SequentialTabPFNSynthesizer(group_col=GROUP_COL, random_state=seed,
                                        **(engine_kwargs or {})).fit(fit_df)
    else:
        s = SequentialAutoregressiveSynthesizer(
            group_col=GROUP_COL, min_samples_leaf=msl, random_state=seed, history_features=history,
            target_transforms=targets, tabpfn_cols=tabpfn_cols, **(engine_kwargs or {})
        ).fit(fit_df)
    if post["pool_mult"] <= 1:
        return s.sample(n_groups), msl, fit_df
    pool = s.sample(round(post["pool_mult"] * n_groups))
    if ref_df is not None:
        out = select_dcr_balanced(pool, fit_df, ref_df, GROUP_COL, n_groups,
                                  target_share=post["target_share"], random_state=seed,
                                  iterations=post["iterations"])
        return out, msl, fit_df
    if post["dedup"]:
        pool = drop_exact_duplicate_groups(pool, fit_df, GROUP_COL)
    out = select_subset_sequential(
        fit_df, pool, GROUP_COL, n_groups, iterations=post["iterations"],
        separation_weight=post["sep_weight"], random_state=seed,
    )
    return out, msl, fit_df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("k", type=int, help=f"day 1..{DAYS}")
    p.add_argument("--order", choices=["shuffled", "file"], default="shuffled")
    p.add_argument("--drift", action="store_true", help="injected-drift branch (days 4, 5)")
    p.add_argument("--sliding", action="store_true", help="train on train_k only (default: cumulative)")
    p.add_argument("--steering", default=None,
                   help="steering TOML (history features + target transforms): builds the steered arm, suffix _steer")
    p.add_argument("--period-size", type=int, default=DAY, help="groups per period")
    p.add_argument("--train-frac", type=float, default=0.5, help="train share of each period")
    p.add_argument("--data", default="csv/sequential-training.csv")
    p.add_argument("--out-dir", default="day3")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    df = load_ordered(a.data, a.order)
    n_groups = df[GROUP_COL].nunique()
    n_periods = -(-n_groups // a.period_size)
    assert 1 <= a.k <= n_periods, f"period must be in 1..{n_periods}"
    sfx = "_file" if a.order == "file" else ""
    if a.drift:
        assert a.order == "shuffled", "--drift is for the shuffled run"
        assert a.k in DRIFT, "--drift only for days 4, 5 (earlier days are identical)"
        df, sfx = drifted(df, a.seed), "_drift"
    if a.sliding:
        sfx += "_slide"
    history, targets, engine, ekw = (), (), "tree", {}
    if a.steering:
        from nogan_synth.steer.generator import load_generator
        engine, ekw = load_generator(a.steering)
        from nogan_synth.steer import load_history_features
        history = load_history_features(a.steering)
        from nogan_synth.steer.target_transforms import load_target_transforms
        targets = load_target_transforms(a.steering)
        sfx += "_steer"
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True)

    gid = df[GROUP_COL].to_numpy()
    in_train = is_train_group(n_groups, a.period_size, a.train_frac)[gid]
    day = gid // a.period_size + 1
    first_day = a.k if a.sliding else 1
    train = df[in_train & (day >= first_day) & (day <= a.k)]
    hold = df[~in_train & (day == a.k)]
    hold.to_csv(out / f"hold_{a.k}{sfx}.csv", index=False)

    n_hold = hold[GROUP_COL].nunique()
    s, msl, used = synth(train, n_hold, a.seed, history, targets=targets, engine=engine, engine_kwargs=ekw)
    used.to_csv(out / f"train_used_{a.k}{sfx}.csv", index=False)  # the rows privacy is measured against
    s.to_csv(out / f"synth_control_{a.k}{sfx}.csv", index=False)
    d = labelled(hold, s, "is_real", a.seed)
    d.to_csv(out / f"disc_control_{a.k}{sfx}.csv", index=False)

    ref = df[~in_train & (day == a.k - 1)] if a.k > 1 else df[in_train & (day == 1)]
    drift = labelled(hold, ref, "is_new", a.seed)
    drift.to_csv(out / f"drift_{a.k}{sfx}.csv", index=False)
    print(f"day {a.k}{sfx}: train {train[GROUP_COL].nunique()} groups (days {first_day}..{a.k})  "
          f"hold {n_hold} (day {a.k})  msl={msl}  disc={d.shape}  drift={drift.shape}")


if __name__ == "__main__":
    main()
