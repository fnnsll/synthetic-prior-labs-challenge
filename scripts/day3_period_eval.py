"""Judge several arms of one period against that period's real holdout (the judging step, not the defender).

Each arm = name=dir, where dir holds day3_prep.py output for period k (hold_k*.csv, synth_control_k*.csv,
train_used_k*.csv). Same judges for every arm: local HistGB proxy (baseline wide table, and + the referee
features of --referee), MOSTLY AI QA accuracy + privacy (qa seeds 42, 1), and optionally the TabPFN API referee.

    .venv/bin/python scripts/day3_period_eval.py 4 bare=day3/d4_bare day3=day3/d4_p2 current=day3/d4_p3 \
        --referee steering.toml --tabpfn --out day3/p4_eval.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import day3_calibrate_core as calib  # noqa: E402
import day3_prep as prep  # noqa: E402
from nogan_synth.evaluate import run_sequential_qa_report  # noqa: E402
from nogan_synth.steer.referee_features import load_referee_features  # noqa: E402


def _read(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d[prep.GROUP_COL] = d[prep.GROUP_COL].astype(str)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int)
    ap.add_argument("arms", nargs="+", help="name=dir")
    ap.add_argument("--referee", default="steering.toml")
    ap.add_argument("--tabpfn", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    referee = load_referee_features(a.referee)
    rows = []
    for spec in a.arms:
        name, d = spec.split("=")
        d = Path(d)
        sfx = next(p.name[len(f"synth_control_{a.k}"):-4] for p in d.glob(f"synth_control_{a.k}*.csv"))
        hol, syn, used = (_read(d / f"{n}_{a.k}{sfx}.csv") for n in ("hold", "synth_control", "train_used"))
        row = dict(arm=name, auc_base=calib.proxy_auc(hol, syn), auc_ref=calib.proxy_auc(hol, syn, referee))
        if a.tabpfn:
            from day3_referee import tabpfn_auc
            row["tabpfn"] = tabpfn_auc(prep.labelled(hol, syn, "is_real", 42))
        for qs in (42, 1):
            _, m = run_sequential_qa_report(syn.copy(), used.copy(), hol.copy(),
                                            report_path=f"/tmp/day3_eval_{name}.html", random_state=qs)
            dd = m.distances
            nndr = dd.nndr_training / dd.nndr_holdout
            rows.append({**row, "qa_seed": qs, "accuracy": m.accuracy.overall, "dcr_share": dd.dcr_share,
                         "nndr": nndr, "privacy_ok": dd.dcr_share <= calib.DCR_RANGE[1] and nndr >= calib.NNDR_RANGE[0]})
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(a.out, index=False)
    agg = {c: "first" for c in ("auc_base", "auc_ref", "tabpfn") if c in r}
    agg.update(accuracy="mean", dcr_share="mean", nndr="min", privacy_ok="mean")
    print(r.groupby("arm", sort=False).agg(agg).round(4).to_string())


if __name__ == "__main__":
    main()
