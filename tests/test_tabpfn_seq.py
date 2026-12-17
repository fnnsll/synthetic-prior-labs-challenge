"""SequentialTabPFNSynthesizer offline (a sklearn classifier stands in for TabPFN): values stay on the
training grid, missingness and categoricals survive, group sizes come from training, lag dynamics are learned."""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from nogan_synth.tabpfn_seq import SequentialTabPFNSynthesizer


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n):
        x = rng.integers(0, 5)
        for t in range(rng.integers(3, 7)):
            x = (x + 1) % 5  # deterministic step: next = lag + 1 mod 5
            rows.append(dict(group_id=f"g{g}", x=int(x), c=rng.choice(["a", "b"]),
                             m=np.nan if rng.random() < 0.6 else float(rng.integers(0, 3))))
    return pd.DataFrame(rows)


def test_grid_missing_sizes_and_dynamics():
    df = _data()
    s = SequentialTabPFNSynthesizer(lags=2, random_state=1,
                                    make_model=lambda: DecisionTreeClassifier(random_state=0)).fit(df)
    out = s.sample(200)
    assert list(out.columns) == list(df.columns)
    assert set(out["x"]) <= set(df["x"]) and out["x"].dtype == df["x"].dtype
    assert set(out["c"]) <= {"a", "b"}
    assert 0.4 < out["m"].isna().mean() < 0.8  # missing drawn as its own class
    assert set(out.groupby("group_id").size()) <= set(df.groupby("group_id").size())
    lag = out.groupby("group_id")["x"].shift(1)
    ok = lag.notna()
    assert ((lag[ok] + 1) % 5 == out.loc[ok, "x"]).mean() > 0.95  # learned the lag-1 rule
    assert out.equals(SequentialTabPFNSynthesizer(lags=2, random_state=1, make_model=lambda: DecisionTreeClassifier(
        random_state=0)).fit(df).sample(200))  # deterministic for a fixed seed


def test_prior_match_restores_marginals():
    from sklearn.dummy import DummyClassifier

    df = _data()
    for pm in (False, True):
        out = SequentialTabPFNSynthesizer(lags=1, random_state=2, prior_match=pm,
                                          make_model=lambda: DummyClassifier(strategy="uniform")).fit(df).sample(3000)
        gap = abs(out["m"].isna().mean() - df["m"].isna().mean())
        assert (gap < 0.03) if pm else (gap > 0.1)  # uniform over 4 m-classes: ~25% missing vs ~60% real


def test_late_weight_upweights_sparse_positions():
    seen = []

    class Rec(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None):
            seen.append((X["t"].to_numpy() if "t" in X else None, sample_weight))
            return super().fit(X, y, sample_weight=sample_weight)

    SequentialTabPFNSynthesizer(lags=1, late_weight=1.0, make_model=Rec).fit(_data())
    t, w = next((t, w) for t, w in seen if w is not None)
    assert abs(w.mean() - 1) < 1e-9
    per_t = {k: w[t == k].sum() for k in np.unique(t)}  # late_weight=1: each position carries equal total weight
    assert max(per_t.values()) / min(per_t.values()) < 1.01


def test_length_feature_ties_content_to_length():
    rng = np.random.default_rng(3)
    rows = []
    for g in range(400):  # long groups carry x = 1, short ones x = 0
        n = rng.choice([3, 8])
        rows += [dict(group_id=f"g{g}", x=int(n == 8), y=float(rng.integers(0, 3))) for _ in range(n)]
    df = pd.DataFrame(rows)
    for lf in (False, True):
        out = SequentialTabPFNSynthesizer(lags=1, random_state=0, length_feature=lf,
                                          make_model=lambda: DecisionTreeClassifier(random_state=0)).fit(df).sample(400)
        size = out.groupby("group_id")["x"].transform("size")
        agree = ((size == 8) == (out["x"] == 1)).mean()
        assert agree > 0.99 if lf else agree < 0.8
