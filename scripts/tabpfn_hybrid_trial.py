"""Trial: TabPFN hybrid generator vs the tree arm on the CI's train-only split (same judges as the gate).

    TABPFN_TOKEN=... .venv/bin/python scripts/tabpfn_hybrid_trial.py day3/steering_base_p3.toml --period 4 \
        --tabpfn-cols james,lucas --referee steering.toml --seed 42 [--judge-tabpfn]
    ... tabpfn_hybrid_trial.py none --period 4 --tabpfn-cols all   # pure TabPFN generator, all 10 columns
    ... tabpfn_hybrid_trial.py none --period 4 --tabpfn-cols none  # tree arm without steering (bare control)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import day3_calibrate_core as calib  # noqa: E402
import day3_prep as prep  # noqa: E402
from steering_validate import privacy, train_split  # noqa: E402
from nogan_synth.steer import load_history_features  # noqa: E402
from nogan_synth.steer.referee_features import load_referee_features  # noqa: E402
from nogan_synth.steer.target_transforms import load_target_transforms  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("steering")
ap.add_argument("--period", type=int, required=True)
ap.add_argument("--tabpfn-cols", required=True)
ap.add_argument("--referee", default="steering.toml")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--judge-tabpfn", action="store_true")
ap.add_argument("--prior-match", action="store_true", help="all: reweight draws to the real per-step marginals")
ap.add_argument("--softmax-temperature", type=float, default=None, help="all: TabPFNClassifier temperature")
ap.add_argument("--tag", default="", help="suffix for the saved CSV")
a = ap.parse_args()

fit, val = train_split(a.period)
n = val[prep.GROUP_COL].nunique()
steer = a.steering != "none"
cols = [] if a.tabpfn_cols in ("all", "none") else a.tabpfn_cols.split(",")
syn, msl, used = prep.synth(fit, n, a.seed, history=load_history_features(a.steering) if steer else (),
                            targets=load_target_transforms(a.steering) if steer else (), tabpfn_cols=cols,
                            engine="tabpfn" if a.tabpfn_cols == "all" else "tree",
                            engine_kwargs=dict(prior_match=a.prior_match, model_kwargs=(
                                {"softmax_temperature": a.softmax_temperature} if a.softmax_temperature else {}))
                            if a.tabpfn_cols == "all" else None)
syn.to_csv(f"day3/hybrid_{a.tabpfn_cols.replace(',', '_')}_p{a.period}_s{a.seed}{a.tag}.csv", index=False)
referee = load_referee_features(a.referee)
dcr, nndr, ok, acc = privacy(syn, used, val, a.seed)
row = dict(arm=f"tabpfn[{a.tabpfn_cols}] steering={a.steering} prior_match={a.prior_match} T={a.softmax_temperature}", seed=a.seed, auc=calib.proxy_auc(val, syn, referee), accuracy=acc,
           dcr_share=dcr, nndr_ratio=nndr, privacy_ok=ok)
if a.judge_tabpfn:
    from day3_referee import tabpfn_auc
    row["tabpfn"] = tabpfn_auc(prep.labelled(val, syn, "is_real", 42, referee=referee))
print(row, flush=True)
