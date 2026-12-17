"""TabPFN hybrid columns in SequentialAutoregressiveSynthesizer, without the API: the draw from a bar
distribution, and a fit/sample round with a stand-in regressor that returns TabPFN's "full" output."""
import numpy as np
import pandas as pd
import tabpfn_client

from nogan_synth.sequential import SequentialAutoregressiveSynthesizer, _draw_full
from nogan_synth.steer.target_transforms import StepChange

BORDERS = np.linspace(-10, 10, 201)


def test_draw_full_hits_the_right_bin():
    logits = np.full((4000, 200), -1e9)
    logits[:2000, 120] = 0.0  # bin [2.0, 2.1)
    logits[2000:, [50, 150]] = 0.0  # half [-5, -4.9), half [5, 5.1)
    x = _draw_full({"logits": logits, "borders": BORDERS}, np.random.default_rng(0))
    assert ((x[:2000] >= 2.0) & (x[:2000] < 2.1)).all()
    far = x[2000:]
    assert np.isclose((far > 0).mean(), 0.5, atol=0.05) and (np.abs(np.abs(far) - 5) < 0.11).all()


class FakeRegressor:
    """Predicts N(mean of y, 1) for every row, as a bar distribution."""

    def fit(self, X, y):
        self.mu = float(np.mean(y))
        return self

    def predict(self, X, output_type="full"):
        mids = (BORDERS[:-1] + BORDERS[1:]) / 2
        logits = np.tile(-0.5 * (mids - self.mu) ** 2, (len(X), 1))
        return {"logits": logits, "borders": BORDERS}


def test_hybrid_fit_sample(monkeypatch):
    monkeypatch.setattr(tabpfn_client, "TabPFNRegressor", FakeRegressor)
    rng = np.random.default_rng(0)
    rows = []
    for g in range(80):
        x = np.round(rng.uniform(10, 30) + rng.normal(0, 1, 6).cumsum())
        rows.append(pd.DataFrame({"group_id": f"g{g}", "x": x, "y": np.round(0.1 * x, 1),
                                  "c": rng.choice(["a", "b"], 6)}))
    df = pd.concat(rows, ignore_index=True)
    s = SequentialAutoregressiveSynthesizer(
        min_samples_leaf=5, random_state=0, tabpfn_cols=["x", "y"],
        target_transforms=[StepChange("x"), StepChange("y", partner="x")],
    ).fit(df)
    assert s.trans_model_.order_.index("x") < s.trans_model_.order_.index("y") < s.trans_model_.order_.index("c")
    out = s.sample(30)
    assert out["group_id"].nunique() == 30 and list(out.columns) == ["group_id", "x", "y", "c"]
    assert np.allclose(out["x"], out["x"].round(0)) and out["x"].between(df.x.min(), df.x.max()).all()
