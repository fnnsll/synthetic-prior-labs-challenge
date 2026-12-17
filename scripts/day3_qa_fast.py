"""MOSTLY AI QA privacy + similarity KPIs for one day3 day, without the full report.

Calls mostlyai.qa's own pipeline pieces (prepare_data_for_embeddings -> _similarity ->
_distances), exactly as qa.report does them, and skips accuracy, coherence, plots and HTML.
Privacy gate: see DCR_RANGE/NNDR_RANGE in day3_calibrate_core.py (derived from prize is_qualified flags).

    .venv/bin/python scripts/day3_qa_fast.py 1 [--order file] [--sliding]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from mostlyai import qa
from mostlyai.qa import _distances, _similarity
from mostlyai.qa._sampling import prepare_data_for_embeddings

sys.path.insert(0, str(Path(__file__).parent))
import day3_prep as prep  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("k", type=int)
    p.add_argument("--order", choices=["shuffled", "file"], default="shuffled")
    p.add_argument("--sliding", action="store_true")
    p.add_argument("--out-dir", default="day3")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    sfx = ("_file" if a.order == "file" else "") + ("_slide" if a.sliding else "")
    out = Path(a.out_dir)
    syn = pd.read_csv(out / f"synth_control_{a.k}{sfx}.csv")
    hol = pd.read_csv(out / f"hold_{a.k}{sfx}.csv")

    # rebuild the train set the synth saw (same logic as day3_prep.main)
    df = prep.load_ordered("csv/sequential-training.csv", a.order)
    gid = df[prep.GROUP_COL].to_numpy()
    in_train = prep.is_train_group(prep.DAY * prep.DAYS)[gid]
    day = gid // prep.DAY + 1
    first_day = a.k if a.sliding else 1
    trn = df[in_train & (day >= first_day) & (day <= a.k)]

    qa.set_random_state(a.seed)
    syn_e, trn_e, hol_e = prepare_data_for_embeddings(
        syn_tgt_data=syn, trn_tgt_data=trn, hol_tgt_data=hol, tgt_context_key=prep.GROUP_COL
    )
    cos_th, cos_ts = _similarity.calculate_cosine_similarities(
        syn_embeds=syn_e, trn_embeds=trn_e, hol_embeds=hol_e
    )
    auc_th, auc_ts = _similarity.calculate_discriminator_auc(
        syn_embeds=syn_e, trn_embeds=trn_e, hol_embeds=hol_e
    )
    d = _distances.calculate_distances(syn_embeds=syn_e, trn_embeds=trn_e, hol_embeds=hol_e)
    dcr_share = _distances.calculate_dcr_share(d["dcr_syn_trn"], d["dcr_syn_hol"])
    nndr_ratio = _distances.calculate_nndr_ratio(d["nndr_syn_trn"], d["nndr_syn_hol"])
    ok = dcr_share <= 0.519 and nndr_ratio >= 0.54  # derived prize boundary

    print(f"day {a.k}{sfx}  rows: syn={len(syn)} trn={len(trn)} hol={len(hol)}  embeds={syn_e.shape}")
    print(f"  similarity: disc AUC trn-syn {auc_ts:.3f} (trn-hol {auc_th:.3f}), "
          f"cosine trn-syn {cos_ts:.4f} (trn-hol {cos_th:.4f})")
    print(f"  privacy: dcr_share {dcr_share:.3f}  nndr_ratio {nndr_ratio:.3f}  "
          f"ims_trn {_distances.calculate_ims(d['dcr_syn_trn']):.4f}  "
          f"ims_hol {_distances.calculate_ims(d['dcr_syn_hol']):.4f}  "
          f"=> {'within' if ok else 'OUTSIDE'} prize qualified ranges")


if __name__ == "__main__":
    main()
