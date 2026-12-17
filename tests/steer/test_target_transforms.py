"""Target transforms (nogan_synth/steer/target_transforms.py): exact round trip, partner ordering, and the
property they exist for -- a persistent series stays persistent after synthesis."""
import numpy as np
import pandas as pd
import pytest

from nogan_synth.sequential import SequentialAutoregressiveSynthesizer
from nogan_synth.steer.target_transforms import StepChange, load_target_transforms


def _trans(n=400, seed=0):
    rng = np.random.default_rng(seed)
    lp = rng.integers(0, 50, n).astype(float)
    p = lp + rng.integers(-3, 4, n)
    lc = np.round(rng.uniform(0, 5, n), 1)
    c = np.round(lc + 0.1 * (p - lp) + rng.choice([-0.1, 0, 0.1], n), 1)
    return pd.DataFrame({"lag__p": lp, "p": p, "lag__c": lc, "c": c})


@pytest.mark.parametrize("partner", [None, "p"])
def test_round_trip_is_exact(partner):
    t = _trans()
    tt = StepChange("c", partner).fit(t)
    lag = t[["lag__c", "lag__p"]].rename(columns=lambda x: x[5:])
    back = tt.inverse(tt.forward(t), lag, t[["c", "p"]])
    np.testing.assert_allclose(back, t["c"])
    if partner:
        assert tt.beta_ == pytest.approx(0.1, abs=0.02)


def _walk(n_groups=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        level, x = rng.uniform(0, 40), []
        for _ in range(8):
            level += rng.normal(0, 1)
            x.append(round(level))
        y = np.round(0.1 * np.array(x) + rng.choice([-0.1, 0, 0.1], 8), 1)
        rows.append(pd.DataFrame({"group_id": f"g{g}", "x": x, "y": y, "z": rng.integers(0, 3, 8)}))
    return pd.concat(rows, ignore_index=True)


def _lag1_acf_of_steps_vs_level(df, col):
    # persistence: mean within-group std of the level relative to its overall std
    return (df.groupby("group_id")[col].std().mean()) / df[col].std()


def test_step_targets_keep_persistence_and_partner_order():
    df = _walk()
    plain = SequentialAutoregressiveSynthesizer(min_samples_leaf=20, random_state=0).fit(df)
    steer = SequentialAutoregressiveSynthesizer(
        min_samples_leaf=20, random_state=0,
        target_transforms=[StepChange("x"), StepChange("y", partner="x")],
    ).fit(df)
    order = steer.trans_model_.order_ if hasattr(steer.trans_model_, "order_") else steer.trans_model_.order
    assert order.index("x") < order.index("y")
    real = _lag1_acf_of_steps_vs_level(df, "x")
    a = _lag1_acf_of_steps_vs_level(plain.sample(300), "x")
    b = _lag1_acf_of_steps_vs_level(steer.sample(300), "x")
    assert abs(b - real) < abs(a - real)  # within-group spread closer to real with step targets
    s = steer.sample(50)
    assert s["x"].between(df.x.min(), df.x.max()).all()
    assert np.allclose(s["y"], s["y"].round(1))


def test_load(tmp_path):
    p = tmp_path / "s.toml"
    p.write_text('[[target]]\ntemplate = "step_change"\ncol = "lucas"\npartner = "james"\nsource = "x"\n')
    (tt,) = load_target_transforms(p)
    assert (tt.col, tt.partner) == ("lucas", "james")


def test_missing_values_restart_instead_of_sticking():
    t = pd.DataFrame({"lag__c": [1.0, np.nan, 2.0, 3.0], "c": [1.5, 2.5, np.nan, 3.5],
                      "lag__p": [0.0, 1.0, np.nan, 2.0], "p": [1.0, 2.0, 3.0, 2.0]})
    tt = StepChange("c", "p").fit(t)
    f = tt.forward(t)
    assert f.iloc[1] == 2.5  # missing lag -> the target is the level itself
    assert np.isnan(f.iloc[2])  # missing current value stays a missing target
    lag = t[["lag__c", "lag__p"]].rename(columns=lambda x: x[5:])
    back = tt.inverse(f, lag, t[["c", "p"]])
    assert back.iloc[1] == 2.5 and np.isnan(back.iloc[2])
    np.testing.assert_allclose(back.iloc[[0, 3]], t["c"].iloc[[0, 3]])


def test_beta_ignores_missing_partner_steps():
    t = _trans()
    t.loc[t.index[::2], "p"] = np.nan  # half the partner steps missing
    assert StepChange("c", "p").fit(t).beta_ == pytest.approx(0.1, abs=0.03)
