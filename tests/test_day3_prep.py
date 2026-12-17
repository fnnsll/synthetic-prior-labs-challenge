import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "day3_prep", Path(__file__).parents[1] / "scripts" / "day3_prep.py"
)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def test_drift_only_touches_days_4_5_and_keeps_marginals():
    n_groups, rows = prep.DAY * prep.DAYS, 4
    gid = np.repeat(np.arange(n_groups), rows)
    df = pd.DataFrame({
        "group_id": gid,
        "emily": np.where(np.arange(len(gid)) % 2, "A0", "A1"),
        "lucas": np.tile(np.arange(rows, dtype=float), n_groups),  # strict upward trend
    })
    out = prep.drifted(df, seed=0)

    lo4, _ = prep.day_range(4)
    early, late = out["group_id"] < lo4, out["group_id"] >= lo4
    pd.testing.assert_frame_equal(out[early], df[early])  # days 1-3 untouched

    for k, (recode, reverse) in prep.DRIFT.items():
        lo, hi = prep.day_range(k)
        b, b0 = out[out.group_id.between(lo, hi - 1)], df[df.group_id.between(lo, hi - 1)]
        a0 = (b0.emily == "A0").sum()
        assert (b.emily == "A0").sum() == a0 - round(recode * a0)
        assert sorted(b.lucas) == sorted(b0.lucas)  # reversal keeps the marginal
        flipped = b.groupby("group_id").lucas.first() == rows - 1
        assert flipped.sum() == round(reverse * prep.DAY)
    assert late.any()


def test_split_is_half_per_day_and_fixed():
    m = prep.is_train_group(prep.DAY * prep.DAYS)
    for k in range(1, prep.DAYS + 1):
        lo, hi = prep.day_range(k)
        assert m[lo:hi].sum() == prep.DAY // 2
    assert (m == prep.is_train_group(prep.DAY * prep.DAYS)).all()
