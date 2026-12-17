"""MOSTLY AI QA breakdown per arm, local and token-free: accuracy parts, overall / overall_max (the ratio used to
compare with the Prize leaderboard), discriminator, and per-column single-column accuracy.

    .venv/bin/python scripts/qa_breakdown.py 5 bare=DIR merged=DIR pr=DIR --out docs/runs/p4-to-p5/qa_breakdown

Per-column accuracy is 1 - TVD between synthetic and holdout over all rows, numerics in 10 quantile bins of the
training data, missing as its own bin (the same idea as QA's univariate accuracy; not QA's exact code).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import day3_prep as prep  # noqa: E402
from nogan_synth.evaluate import run_sequential_qa_report  # noqa: E402


def col_accuracy(syn: pd.DataFrame, hol: pd.DataFrame, trn: pd.DataFrame) -> pd.Series:
    out = {}
    for c in trn.columns.drop(prep.GROUP_COL):
        if pd.api.types.is_numeric_dtype(trn[c]):
            edges = np.unique(np.nanquantile(trn[c].astype(float), np.linspace(0, 1, 11)))
            b = lambda s: pd.cut(s.astype(float), edges, include_lowest=True).astype(str)  # NaN / out of range -> own bin
        else:
            b = lambda s: s.astype(str)
        p, q = b(syn[c]).value_counts(normalize=True), b(hol[c]).value_counts(normalize=True)
        out[c] = 1 - 0.5 * p.sub(q, fill_value=0).abs().sum()
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int)
    ap.add_argument("arms", nargs="+", help="name=dir (day3_prep.py output)")
    ap.add_argument("--seeds", default="42,1")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.csv and <out>_columns.csv")
    a = ap.parse_args()
    rows, cols = [], {}
    for spec in a.arms:
        name, d = spec.split("=")
        d = Path(d)
        sfx = next(p.name[len(f"synth_control_{a.k}"):-4] for p in d.glob(f"synth_control_{a.k}*.csv"))
        hol, syn, used = (pd.read_csv(d / f"{n}_{a.k}{sfx}.csv") for n in ("hold", "synth_control", "train_used"))
        cols[name] = col_accuracy(syn, hol, used)
        for qs in map(int, a.seeds.split(",")):
            _, m = run_sequential_qa_report(syn.copy(), used.copy(), hol.copy(),
                                            report_path=f"/tmp/qa_breakdown_{name}.html", random_state=qs)
            acc = m.accuracy
            rows.append(dict(arm=name, qa_seed=qs, **acc.model_dump(), ratio=acc.overall / acc.overall_max,
                             disc_auc=m.similarity.discriminator_auc_training_synthetic,
                             disc_auc_real=m.similarity.discriminator_auc_training_holdout))
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(f"{a.out}.csv", index=False)
    pd.DataFrame(cols).to_csv(f"{a.out}_columns.csv")
    print(r.drop(columns="qa_seed").groupby("arm", sort=False).mean().round(4).T.to_string())
    print(pd.DataFrame(cols).round(4).to_string())


if __name__ == "__main__":
    main()
