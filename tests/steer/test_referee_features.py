"""Contract tests for referee features (nogan_synth/steer/referee_features.py). A steering PR adding a
template adds its constructor args to CASES."""
import numpy as np
import pandas as pd
import pytest

from nogan_synth.steer.referee_features import TEMPLATES, Acf, compute_all, load_referee_features

CASES = {
    "acf": dict(col="x", k=2),
    "corr": dict(col="x", partner="y"),
    "diff_corr": dict(col="x", partner="y"),
    "residual_acf": dict(col="x", partner="y"),
    "abs_diff": dict(col="x", k=2),
    "const_frac": dict(col="y"),
    "n_missing": dict(col="y"),
    "cat_eta": dict(col="x", cat="c"),
}


def _seq(n_groups=30, seed=0):
    rng = np.random.default_rng(seed)
    lens = rng.integers(4, 9, n_groups)
    gid = np.repeat([f"g{i}" for i in range(n_groups)], lens)
    x = rng.normal(size=len(gid)).cumsum()
    y = np.round(np.where(rng.random(len(gid)) < 0.15, np.nan, rng.normal(size=len(gid))), 0)
    c = rng.choice(["a", "b", "c"], len(gid))
    return pd.DataFrame({"group_id": gid, "x": x, "y": y, "c": c})


def test_every_template_has_a_case():
    assert set(CASES) == set(TEMPLATES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_one_value_per_group_deterministic_order_free(name):
    df = _seq()
    f = TEMPLATES[name](**CASES[name])
    out = f.compute(df)
    assert out.index.tolist() == df["group_id"].unique().tolist()
    pd.testing.assert_series_equal(out, f.compute(df))
    # reversing the order of groups (not of rows within a group) gives the same values
    rev = pd.concat([g for _, g in df.groupby("group_id", sort=False)][::-1])
    if name != "residual_acf":  # pooled fit is order-free too, but float sums may differ in last bits
        pd.testing.assert_series_equal(f.compute(rev).loc[out.index], out)
    else:
        np.testing.assert_allclose(f.compute(rev).loc[out.index], out, rtol=1e-9)


def test_acf_known_value():
    df = pd.DataFrame({"group_id": ["a"] * 6, "x": [1.0, -1, 1, -1, 1, -1]})
    assert Acf("x", 2).compute(df).iloc[0] == pytest.approx(1.0)
    assert Acf("x", 1).compute(df).iloc[0] == pytest.approx(-1.0)


def test_step_acf_known_value():
    df = pd.DataFrame({"group_id": ["a"] * 7, "x": [0.0, 1, 0, 1, 0, 1, 0]})  # steps +1,-1,+1,...
    assert Acf("x", 1, step=True).compute(df).iloc[0] == pytest.approx(-1.0)
    assert Acf("x", 2, step=True).compute(df).iloc[0] == pytest.approx(1.0)
    assert Acf("x", 2, step=True).name == "ref__dacf2__x"


def test_cat_eta_known_values():
    from nogan_synth.steer.referee_features import CatEta

    df = pd.DataFrame({"group_id": ["a"] * 4 + ["b"] * 4, "x": [1.0, 1, 5, 5, 1, 5, 1, 5],
                       "c": ["p", "p", "q", "q", "p", "p", "q", "q"]})
    out = CatEta("x", "c").compute(df)
    assert out["a"] == pytest.approx(1.0) and out["b"] == pytest.approx(0.0)


def test_load_and_compute_all(tmp_path):
    p = tmp_path / "s.toml"
    p.write_text('[[referee]]\ntemplate = "acf"\ncol = "x"\nk = 2\nsource = "s"\n')
    feats = load_referee_features(p)
    out = compute_all(_seq(), feats)
    assert list(out.columns) == ["ref__acf2__x"]
