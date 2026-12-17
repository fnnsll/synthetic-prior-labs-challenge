"""Contract tests for steering history features (see nogan_synth/steer/history_features.py).
Every template in TEMPLATES must pass the no-lookahead test; a steering PR adding a template
adds its constructor args to CASES."""
import numpy as np
import pandas as pd
import pytest

from nogan_synth import SequentialAutoregressiveSynthesizer
from nogan_synth.steer import TEMPLATES, load_history_features

CASES = {
    "lag": dict(col="x", k=2),
    "running_mean": dict(col="x"),
    "delta": dict(col="x"),
    "missing_count": dict(col="y"),
    "lag_residual": dict(col="x", partner="y"),
}


def _seq(n_groups=40, seed=0):
    rng = np.random.default_rng(seed)
    lens = rng.integers(3, 8, n_groups)
    gid = np.repeat([f"g{i}" for i in range(n_groups)], lens)
    x = rng.normal(size=len(gid)).cumsum()
    y = np.where(rng.random(len(gid)) < 0.2, np.nan, rng.normal(size=len(gid)))
    cat = rng.choice(["a", "b"], len(gid))
    return pd.DataFrame({"group_id": gid, "x": x, "y": y, "c": cat})


def test_every_template_has_a_case():
    assert set(CASES) == set(TEMPLATES)


@pytest.mark.parametrize("name,args", [(n, CASES[n]) for n in sorted(CASES)] + [("delta", dict(col="x", k=3))])
def test_no_lookahead_and_deterministic(name, args):
    df = _seq()
    f = TEMPLATES[name](**args).fit(df)
    full = f.transform(df)
    pd.testing.assert_series_equal(full, f.transform(df))
    assert full.index.equals(df.index)
    pos = df.groupby("group_id", sort=False).cumcount()
    for t in range(pos.max() + 1):
        trunc = df[pos <= t]
        at_t = pos[pos <= t] == t
        pd.testing.assert_series_equal(
            f.transform(trunc)[at_t], full[pos == t], check_names=False
        )


def test_load_from_toml(tmp_path):
    p = tmp_path / "steering.toml"
    p.write_text('[[history]]\ntemplate = "lag"\ncol = "x"\nk = 3\nreason = "r"\nsource = "s"\n')
    (f,) = load_history_features(p)
    assert f.name == "hist__lag3__x"


def test_history_for_next_matches_full_transform():
    df = _seq(n_groups=10)
    df = df[df.groupby("group_id").cumcount() < 3].reset_index(drop=True)  # every group has t=0..2
    feats = [TEMPLATES[n](**CASES[n]) for n in sorted(CASES)]
    synth = SequentialAutoregressiveSynthesizer(history_features=feats, min_samples_leaf=3,
                                                random_state=0).fit(df)
    t = df.groupby("group_id").cumcount()
    frames = [df[t < 2].assign(_t=t[t < 2])]
    ids = df["group_id"].unique()
    got = synth._history_for_next(frames, ids, 2)
    want = synth._history(df)[(t == 2).to_numpy()].reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want)


def test_sequential_with_history_samples():
    df = _seq(n_groups=60)
    feats = [TEMPLATES[n](**CASES[n]) for n in sorted(CASES)]
    synth = SequentialAutoregressiveSynthesizer(history_features=feats, min_samples_leaf=3,
                                                random_state=0).fit(df)
    assert synth.trans_model_.order_[: 3 + len(feats)][3:] == [f.name for f in feats]
    out = synth.sample(25)
    assert out["group_id"].nunique() == 25
    assert list(out.columns) == ["group_id", "x", "y", "c"]
    assert out["x"].notna().all()


def test_delta_k_known_values():
    from nogan_synth.steer.history_features import Delta

    df = pd.DataFrame({"group_id": ["a"] * 6, "x": [0.0, 1, 3, 6, 10, 15]})
    np.testing.assert_array_equal(Delta("x").transform(df).to_numpy()[2:], [1, 2, 3, 4])
    np.testing.assert_array_equal(Delta("x", k=3).transform(df).to_numpy()[4:], [1, 2])
    assert Delta("x").name == "hist__delta__x" and Delta("x", 2).name == "hist__delta2__x"
