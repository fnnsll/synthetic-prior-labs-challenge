"""CI gate for a steering PR: does the steered synthesizer beat the control on *training* data,
without breaking privacy? Never reads a holdout (hold_k stays a one-shot test for the period run).

Data: train_1..P of the shuffled order (P = [meta].period in the steering TOML), split by group into
fit / validation halves (seeded). Both arms are fit on the fit half and judged on the validation half:
- fidelity: local HistGB discriminator AUC (validation real vs synth), mean over synth seeds
- privacy:  mostlyai qa dcr_share / nndr_ratio (prize ranges), pass rate over synth seeds
Gate (exit 1 on failure): steered privacy pass rate >= --min-pass-rate, and steered mean AUC lower than
control by at least --min-gain. Writes a markdown summary (for the PR / $GITHUB_STEP_SUMMARY).

    .venv/bin/python scripts/steering_validate.py steering.toml --summary steering_summary.md
"""
import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import day3_calibrate_core as calib  # noqa: E402  (proxy_auc, prize ranges)
import day3_prep as prep  # noqa: E402
from nogan_synth.evaluate import run_sequential_qa_report  # noqa: E402
from nogan_synth.steer import load_history_features  # noqa: E402
from nogan_synth.steer.target_transforms import load_target_transforms  # noqa: E402
from nogan_synth.steer.generator import load_generator  # noqa: E402
from nogan_synth.steer.referee_features import load_referee_features  # noqa: E402

VAL_SEED = 123


def privacy(syn, fit, val, seed):
    _, m = run_sequential_qa_report(syn.copy(), fit.copy(), val.copy(),
                                    report_path="/tmp/steering_validate.html", random_state=seed)
    d = m.distances
    nndr = d.nndr_training / d.nndr_holdout
    ok = calib.DCR_RANGE[0] <= d.dcr_share <= calib.DCR_RANGE[1] and \
        calib.NNDR_RANGE[0] <= nndr <= calib.NNDR_RANGE[1]
    return d.dcr_share, nndr, ok, m.accuracy.overall


def per_feature(real, syn, referee):
    """Per frozen finding: univariate separability |AUC - 0.5| + 0.5 (real vs syn) and group means."""
    from sklearn.metrics import roc_auc_score
    from nogan_synth.steer.referee_features import compute_all

    for f in referee:
        f.fit(real)
    r, s = compute_all(real, referee), compute_all(syn, referee)
    out = {}
    for c in r.columns:
        x = pd.concat([r[c], s[c]]).astype(float)
        x = x.fillna(x.median())
        auc = roc_auc_score(np.r_[np.ones(len(r)), np.zeros(len(s))], x)
        out[c] = dict(auc=max(auc, 1 - auc), mean=s[c].mean(), real_mean=r[c].mean())
    return out


def per_column(real, syn, use_tabpfn=False):
    """Per source column: real-vs-synthetic AUC of that column's block alone (its 10 positions + summaries
    + seq_len). Names the column a giveaway lives in, which Autofit (experiment-level scores) does not.
    HistGB always; TabPFN API too when asked (~10k tokens a column)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    t = prep.labelled(real, syn, "is_real", 42)
    y = t["is_real"].to_numpy()
    out = {}
    for c in [c for c in real.columns if c != prep.GROUP_COL]:
        X = t[[k for k in t.columns if k.startswith(c + "__")] + ["seq_len"]].apply(pd.to_numeric, errors="coerce")
        p = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, y, method="predict_proba",
                              cv=StratifiedKFold(8, shuffle=True, random_state=0))[:, 1]
        out[c] = {"histgb": roc_auc_score(y, p)}
        if use_tabpfn:
            from day3_referee import tabpfn_auc
            out[c]["tabpfn"] = tabpfn_auc(X.assign(is_real=y))
    return out


def covered_columns(path) -> set[str]:
    """Columns named by any steering entry (history, target, referee) of a steering TOML."""
    cfg = tomllib.loads(Path(path).read_text())
    keys = ("col", "partner")
    return {e[k] for sec in ("history", "target", "referee") for e in cfg.get(sec, []) for k in keys if k in e}


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "day3" / "cache"


def cached_synth(cfg, period, seed, fit, n, **kw):
    """prep.synth, cached on disk. Key: the steering file, every generator source file, period, seed, size and the
    privacy-core settings; any code or config change misses. Why: the defender's draft gate and the gate stage
    regenerate identical arms, and a TabPFN-engine arm costs ~1.2M API tokens (docs/process.md §5)."""
    import hashlib
    import pickle

    h = hashlib.sha256(Path(cfg).read_bytes() if cfg else b"none")
    for f in sorted((ROOT / "src" / "nogan_synth").rglob("*.py")) + [ROOT / "scripts" / "day3_prep.py"]:
        h.update(f.read_bytes())
    h.update(f"{period}|{seed}|{n}|{prep.POST}".encode())
    path = CACHE / f"{h.hexdigest()[:20]}.pkl"
    if path.exists():
        syn, msl, used_ids = pickle.loads(path.read_bytes())
        print(f"cache hit {path.name}: no regeneration", flush=True)
        return syn, msl, fit[fit[prep.GROUP_COL].isin(used_ids)]
    syn, msl, used = prep.synth(fit, n, seed, **kw)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps((syn, msl, set(used[prep.GROUP_COL]))))
    return syn, msl, used


def train_split(period: int):
    """Train-only fit/val halves of periods 1..period (holdouts never touched)."""
    df = prep.load_ordered("csv/sequential-training.csv")
    gid = df[prep.GROUP_COL].to_numpy()
    df[prep.GROUP_COL] = df[prep.GROUP_COL].astype(str)
    in_train = prep.is_train_group(len(set(gid)))[gid]
    train = df[in_train & (gid // prep.DAY + 1 <= period)]
    ids = train[prep.GROUP_COL].unique()
    val_ids = set(np.random.default_rng(VAL_SEED).permutation(ids)[: len(ids) // 2])
    is_val = train[prep.GROUP_COL].isin(val_ids)
    return train[~is_val], train[is_val]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steering")
    ap.add_argument("--synth-seeds", default="42,7,11")
    ap.add_argument("--min-gain", type=float, default=0.0, help="required control-minus-steered AUC")
    ap.add_argument("--min-pass-rate", type=float, default=2 / 3)
    ap.add_argument("--max-acc-drop", type=float, default=0.005,
                    help="steered MOSTLY AI accuracy may fall at most this far below control (the leaderboard metric; "
                         "the judges alone passed a change that cost 0.13 accuracy in period 4)")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--tabpfn", action="store_true",
                    help="also judge each arm with the TabPFN API referee (first synth seed only, ~100k tokens/arm; "
                         "needs TABPFN_TOKEN) and gate on its gain; TabPFN sees what the local HistGB judge misses")
    ap.add_argument("--per-column", action="store_true",
                    help="per-source-column block AUC table; the defender uses it when an Autofit finding points "
                         "at specific columns (not run by default)")
    ap.add_argument("--base", default=None,
                    help="steering TOML of the merged base branch: the control arm uses its history/targets, so "
                         "a PR must beat what is already merged, not the unsteered core (judge = PR's referee)")
    a = ap.parse_args()

    period = tomllib.loads(Path(a.steering).read_text())["meta"]["period"]
    fit, val = train_split(period)
    val_ids = set(val[prep.GROUP_COL])
    # the judge: baseline wide table + every frozen finding ([[referee]] in the steering TOML)
    referee = load_referee_features(a.steering)
    rows, feats = [], []
    # noise floor: real fit groups judged against real val groups
    for c, v in per_feature(val, fit, referee).items():
        feats.append(dict(arm="real_floor", seed=0, feature=c, **v))
    seeds, tab_auc, cols = list(map(int, a.synth_seeds.split(","))), {}, []
    for arm, hist_cfg in [("control", a.base), ("steered", a.steering)]:
        for ss in seeds:
            hist = load_history_features(hist_cfg) if hist_cfg else ()
            targets = load_target_transforms(hist_cfg) if hist_cfg else ()
            engine, ekw = load_generator(hist_cfg)
            # same core as the period runs (post-processing included): CI judges the production model
            syn, msl, used = cached_synth(hist_cfg, period, ss, fit, len(val_ids), history=hist, targets=targets,
                                          engine=engine, engine_kwargs=ekw)
            dcr, nndr, ok, acc = privacy(syn, used, val, ss)
            if a.per_column and ss == seeds[0]:
                for c, v in per_column(val, syn, a.tabpfn and arm == "steered").items():
                    cols.append(dict(arm=arm, column=c, **v))
            if a.tabpfn and ss == seeds[0]:
                from day3_referee import tabpfn_auc
                tab_auc[arm] = tabpfn_auc(prep.labelled(val, syn, "is_real", 42, referee=referee))
                print(f"TabPFN referee {arm}: {tab_auc[arm]:.4f}", flush=True)
            rows.append(dict(arm=arm, seed=ss, msl=msl, auc=calib.proxy_auc(val, syn, referee), accuracy=acc,
                             dcr_share=dcr, nndr_ratio=nndr, privacy_ok=ok))
            print(rows[-1], flush=True)
            for c, v in per_feature(val, syn, referee).items():
                feats.append(dict(arm=arm, seed=ss, feature=c, **v))
    r = pd.DataFrame(rows)
    s = r.groupby("arm").agg(auc=("auc", "mean"), auc_sd=("auc", "std"), accuracy=("accuracy", "mean"),
                             dcr_share=("dcr_share", "mean"), nndr_ratio=("nndr_ratio", "median"),
                             privacy_pass=("privacy_ok", "mean"))
    gain = s.loc["control", "auc"] - s.loc["steered", "auc"]
    checks = {
        f"steered privacy pass rate {s.loc['steered', 'privacy_pass']:.2f} >= {a.min_pass_rate:.2f}":
            s.loc["steered", "privacy_pass"] >= a.min_pass_rate,
        f"AUC gain (control - steered) {gain:+.4f} > {a.min_gain:.4f}": gain > a.min_gain,
        f"accuracy {s.loc['control', 'accuracy']:.4f} -> {s.loc['steered', 'accuracy']:.4f}, drop <= {a.max_acc_drop}":
            s.loc["control", "accuracy"] - s.loc["steered", "accuracy"] <= a.max_acc_drop,
    }
    if a.tabpfn:
        tgain = tab_auc["control"] - tab_auc["steered"]
        checks[f"TabPFN referee gain {tab_auc['control']:.4f} -> {tab_auc['steered']:.4f} ({tgain:+.4f}) > 0"] = tgain > 0
    md = [f"## Steering validation — `{a.steering}` (period {period}, train-only split, "
          f"fit {fit[prep.GROUP_COL].nunique()} / val {len(val_ids)} groups, core post {prep.POST}, "
          f"judge + {len(referee)} referee features)", "",
          "```", s.round(4).to_string(), "```", "", *[f"- {'✅' if ok else '❌'} {c}" for c, ok in checks.items()]]
    f = pd.DataFrame(feats)
    auc = f.pivot_table(index="feature", columns="arm", values="auc", aggfunc="mean")
    mean = f.pivot_table(index="feature", columns="arm", values="mean", aggfunc="mean")
    tab = pd.DataFrame({"real_mean": f[f.arm == "real_floor"].set_index("feature")["real_mean"],
                        "control_mean": mean["control"], "steered_mean": mean["steered"],
                        "floor_auc": auc["real_floor"], "control_auc": auc["control"],
                        "steered_auc": auc["steered"]})
    tab["steer_gain"] = tab.control_auc - tab.steered_auc
    f.to_csv(Path(a.summary or "steering_summary.md").with_suffix(".features.csv"), index=False)
    md += ["", "Per frozen finding (univariate real-vs-synthetic AUC, 0.5 = indistinguishable; "
           "floor = real fit vs real val):", "", "```", tab.round(3).to_string(), "```"]
    if cols:
        md += per_column_md(cols, a)
    text = "\n".join(md)
    print(text)
    if a.summary:
        Path(a.summary).write_text(text + "\n")
    sys.exit(0 if all(checks.values()) else 1)


def per_column_md(cols, a):
    pc = pd.DataFrame(cols).pivot_table(index="column", columns="arm", aggfunc="first")
    pc.columns = [f"{arm}_{m}" for m, arm in pc.columns]
    cov = covered_columns(a.steering)
    pc["covered"] = ["yes" if c in cov else "NO" for c in pc.index]
    pc = pc.sort_values([c for c in ("steered_tabpfn", "steered_histgb") if c in pc][0], ascending=False)
    pc.to_csv(Path(a.summary or "steering_summary.md").with_suffix(".columns.csv"))
    return ["", "Per column (that column's block alone, real-vs-synthetic AUC, first synth seed; covered = named by "
            "a steering entry):", "", "```", pc.round(3).to_string(), "```"]


if __name__ == "__main__":
    main()
