import numpy as np
import pandas as pd

from nogan_synth.resample import select_dcr_balanced


def _seq(n, seed, prefix):
    rng = np.random.default_rng(seed)
    gid = np.repeat([f"{prefix}{i}" for i in range(n)], 3)
    return pd.DataFrame({"group_id": gid, **{c: rng.normal(size=len(gid)) for c in "abcdefghijkl"}})


def test_deterministic_regardless_of_global_rng():
    fit, ref, pool = _seq(60, 0, "f"), _seq(60, 1, "r"), _seq(80, 2, "p")
    outs = []
    for g in (1, 2):
        np.random.seed(g)
        outs.append(select_dcr_balanced(pool, fit, ref, "group_id", 20, random_state=0, iterations=50))
    pd.testing.assert_frame_equal(*outs)
