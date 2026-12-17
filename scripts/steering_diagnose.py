"""Defender diagnostics on the train-only split (mandate rule 6: never on holdouts).

Step autocorrelation of numeric columns at lags 1..4: real val groups vs synthetic groups from the given
steering, fit on the fit half (same split and core as steering_validate.py).

    .venv/bin/python scripts/steering_diagnose.py steering.toml [--cols james,david] [--period 3]
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import day3_prep as prep  # noqa: E402
from steering_validate import train_split  # noqa: E402
from nogan_synth.steer import load_history_features  # noqa: E402
from nogan_synth.steer.target_transforms import load_target_transforms  # noqa: E402


def step_acf(df: pd.DataFrame, col: str, lags=(1, 2, 3, 4)) -> list[float]:
    st = df.groupby(prep.GROUP_COL, sort=False)[col].diff()
    out = []
    for k in lags:
        a = st.groupby(df[prep.GROUP_COL]).shift(k)
        ok = a.notna() & st.notna()
        out.append(float(np.corrcoef(st[ok], a[ok])[0, 1]))
    return out


NUMERIC = ["david", "jacob", "james", "lucas", "mary", "mike", "sarah"]
CATEGORICAL = ["alice", "emily", "john"]


def pair_table(real: pd.DataFrame, syn: pd.DataFrame) -> pd.DataFrame:
    """Every numeric pair (level corr, step corr) and categorical x numeric eta²: real mean, synth mean and
    the statistic's own real-vs-synthetic AUC (0.5 = indistinguishable). Names targets for the next PR."""
    from itertools import combinations
    from sklearn.metrics import roc_auc_score
    from nogan_synth.steer.referee_features import CatEta, Corr, DiffCorr

    feats = [Corr(a, b) for a, b in combinations(NUMERIC, 2)] + [DiffCorr(a, b) for a, b in combinations(NUMERIC, 2)]
    feats += [CatEta(n, c) for c in CATEGORICAL for n in NUMERIC]
    rows = []
    for f in feats:
        r, s = f.compute(real), f.compute(syn)
        x = pd.concat([r, s]).astype(float)
        x = x.fillna(x.median())
        auc = roc_auc_score(np.r_[np.ones(len(r)), np.zeros(len(s))], x)
        rows.append(dict(stat=f.name, real=r.mean(), synth=s.mean(), auc=max(auc, 1 - auc)))
    return pd.DataFrame(rows).sort_values("auc", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steering", nargs="+", help="one or more steering TOMLs ('none' = bare core)")
    ap.add_argument("--cols", default="james,david")  # step acf columns
    ap.add_argument("--period", type=int, default=None, help="default: [meta].period of the first TOML")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pairs", action="store_true", help="also the all-pairs table (corr, step corr, cat eta²)")
    a = ap.parse_args()
    first = next((p for p in a.steering if p != "none"), None)
    period = a.period or tomllib.loads(Path(first).read_text())["meta"]["period"]
    fit, val = train_split(period)
    cols = a.cols.split(",")
    rows = [dict(arm="real val", col=c, **dict(zip(["lag1", "lag2", "lag3", "lag4"], step_acf(val, c)))) for c in cols]
    for p in a.steering:
        hist = load_history_features(p) if p != "none" else ()
        tgt = load_target_transforms(p) if p != "none" else ()
        syn, _, _ = prep.synth(fit, val[prep.GROUP_COL].nunique(), a.seed, history=hist, targets=tgt)
        if a.pairs:
            t = pair_table(val, syn)
            t.to_csv(f"day3/diag_pairs_{Path(p).stem}_p{period}.csv", index=False)
            print(f"\n{p}: top 15 statistics by real-vs-synthetic AUC (floor ~0.52)")
            print(t.head(15).round(3).to_string(index=False))
        rows += [dict(arm=p, col=c, **dict(zip(["lag1", "lag2", "lag3", "lag4"], step_acf(syn, c)))) for c in cols]
    print(f"step autocorrelation, train-only split (period {period}, fit {fit[prep.GROUP_COL].nunique()} / "
          f"val {val[prep.GROUP_COL].nunique()} groups, synth seed {a.seed})")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
