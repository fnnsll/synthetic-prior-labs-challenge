"""Pure TabPFN sequential generator: every value of every group is drawn from a TabPFN classifier.

Why a classifier for every column: all 10 columns of csv/sequential-training.csv have <= 63 distinct values
(TabPFN v4 API allows 160 classes) and numeric ones sit on fixed grids, so a classifier over the observed
values gives an exact discrete predictive distribution, with "missing" as its own class (a regressor
never draws a missing value; jacob is 80% missing).

Inputs (no hand-made steering features): raw values at lags 1..``lags`` of all columns (categoricals as
codes, missing as NaN), the step index t, and the columns already drawn at this step. Row 0 is a chain over
the columns (first column from its empirical distribution). One fitted classifier per column per regime
(row 0 / later rows); each sampling step costs one predict call per column.

Priors (two outs, both off by default):
- ``model_kwargs``: passed to ``TabPFNClassifier`` (e.g. ``softmax_temperature``: >1 flattens, <1 sharpens;
  ``n_estimators``; ``average_before_softmax``). Avoid ``balance_probabilities`` here: it pulls toward uniform
  classes, away from the real prior.
- ``prior_match``: at each step, reweight the batch's predicted probabilities so their mean equals the real
  per-step class frequencies (one Saerens-style prior-shift step: p *= prior / mean(p), renormalise). No extra
  API calls. Fixes single-column marginals by construction; it does not fix joint drift, it only hides its
  marginal symptom.
- ``late_weight``: step rows are weighted (rows at t / rows at t=1) ** -late_weight in ``fit`` (sample_weight), so
  sparse late positions count more (0 = off, 1 = every position counts equally). No extra API calls.
  Measured with a random-forest stand-in: no effect beyond seed noise (docs/day3-decisions.md).
- ``length_feature``: every model also sees the group's total length L (known before generation: it is drawn
  first). Why: in the real data L predicts content from step 0 (james/emily/lucas step-0 TVD long vs short groups
  0.61-0.72 vs ~0.05 random split), so length-blind content gives long groups short-group histories, which shows
  up as drift at late steps, where only long groups remain.
"""
import numpy as np
import pandas as pd

from .sequential import _group_id


def _draw(model, X: pd.DataFrame, rng: np.random.Generator, prior: np.ndarray | None = None) -> np.ndarray:
    p = np.asarray(model.predict_proba(X), float)
    p /= p.sum(axis=1, keepdims=True)
    if prior is not None:  # prior shift: batch-mean probability -> real per-step class frequency
        target = prior[np.asarray(model.classes_)]
        p *= (target / target.sum()) / np.maximum(p.mean(axis=0), 1e-12)
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    idx = (p.cumsum(axis=1) < rng.random((len(p), 1))).sum(axis=1).clip(0, p.shape[1] - 1)
    return np.asarray(model.classes_)[idx].astype(int)


class SequentialTabPFNSynthesizer:
    def __init__(self, group_col: str = "group_id", lags: int = 3, random_state=None, make_model=None,
                 model_kwargs: dict | None = None, prior_match: bool = False, late_weight: float = 0.0,
                 length_feature: bool = False):
        self.group_col, self.lags, self.random_state = group_col, lags, random_state
        self.make_model, self.model_kwargs, self.prior_match = make_model, model_kwargs or {}, prior_match
        self.late_weight, self.length_feature = late_weight, length_feature

    def _model(self):
        if self.make_model is not None:
            return self.make_model()
        from tabpfn_client import TabPFNClassifier

        return TabPFNClassifier(**self.model_kwargs)

    def _cur(self, codes: np.ndarray, upto: int) -> dict:
        return {f"cur__{c}": self.feat_[c][codes[:, j]] for j, c in enumerate(self.cols_[:upto])}

    def _lagged(self, codes_hist: list, t: int) -> dict:
        out = {}
        for k in range(1, self.lags + 1):
            for j, c in enumerate(self.cols_):
                v = self.feat_[c][codes_hist[t - k][:, j]] if t - k >= 0 else np.full(len(codes_hist[0]), np.nan)
                out[f"l{k}__{c}"] = v
        return out

    def fit(self, df: pd.DataFrame) -> "SequentialTabPFNSynthesizer":
        self.cols_ = [c for c in df.columns if c != self.group_col]
        self.dtypes_ = df[self.cols_].dtypes
        self.values_, self.feat_ = {}, {}
        codes = np.empty((len(df), len(self.cols_)), int)
        for j, c in enumerate(self.cols_):
            vals = np.sort(df[c].dropna().unique())
            k = len(vals)
            cj = pd.Categorical(df[c], categories=vals).codes.astype(int)
            codes[:, j] = np.where(cj < 0, k, cj)  # missing = class k
            self.values_[c] = np.append(vals.astype(object), np.nan)
            numeric = pd.api.types.is_numeric_dtype(df[c])
            self.feat_[c] = np.append(vals.astype(float) if numeric else np.arange(k, dtype=float), np.nan)

        gid = df[self.group_col].to_numpy()
        t = df.groupby(self.group_col, sort=False).cumcount().to_numpy()
        self.group_sizes_ = df.groupby(self.group_col, sort=False).size().to_numpy()
        feats = pd.DataFrame(np.column_stack([self.feat_[c][codes[:, j]] for j, c in enumerate(self.cols_)]),
                             columns=self.cols_)
        L = df.groupby(self.group_col, sort=False)[self.group_col].transform("size").to_numpy(float)
        Lf = pd.DataFrame({"L": L}) if self.length_feature else pd.DataFrame(index=range(len(df)))
        X = pd.concat([pd.DataFrame({"t": t.astype(float)}), Lf], axis=1)
        for k in range(1, self.lags + 1):
            lag = feats.groupby(gid, sort=False).shift(k)
            X = pd.concat([X, lag.add_prefix(f"l{k}__")], axis=1)
        X = X[["t", *Lf.columns] + [f"l{k}__{c}" for k in range(1, self.lags + 1) for c in self.cols_]]
        first, step = t == 0, t > 0
        n_at = np.bincount(t)
        w = (n_at[t[step]] / n_at[1]) ** -self.late_weight
        w = w / w.mean()
        # real class frequencies per step position (for prior_match); +0.5 smoothing for sparse late steps
        self.prior_ = {c: np.array([np.bincount(codes[t == tt, j], minlength=len(self.values_[c])) + 0.5
                                    for tt in range(t.max() + 1)]) for j, c in enumerate(self.cols_)}

        y0 = codes[first, 0]
        self.p0_ = np.bincount(y0, minlength=len(self.values_[self.cols_[0]])) / len(y0)
        self.first_models_, self.step_models_ = {}, {}
        for j, c in enumerate(self.cols_):
            cur = feats[self.cols_[:j]].add_prefix("cur__")
            if j > 0 or self.length_feature:
                self.first_models_[c] = self._model().fit(pd.concat([Lf, cur], axis=1)[first], codes[first, j])
            Xs = pd.concat([X, cur], axis=1)[step]
            kw = {"sample_weight": w} if self.late_weight else {}
            self.step_models_[c] = self._model().fit(Xs, codes[step, j], **kw)
        return self

    def sample(self, n_groups: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        sizes = rng.choice(self.group_sizes_, size=n_groups)
        ids = _group_id(n_groups, rng)
        hist = []  # codes per step, (n_groups, n_cols); rows of finished groups are carried but not emitted
        for t in range(sizes.max()):
            active = np.flatnonzero(sizes > t)
            codes = np.zeros((n_groups, len(self.cols_)), int)
            Lb = {"L": sizes[active].astype(float)} if self.length_feature else {}
            base = Lb if t == 0 else {"t": np.full(len(active), float(t)), **Lb,
                                       **{k: v[active] for k, v in self._lagged(hist, t).items()}}
            for j, c in enumerate(self.cols_):
                if t == 0 and j == 0 and not self.length_feature:
                    codes[active, 0] = rng.choice(len(self.p0_), size=len(active), p=self.p0_)
                    continue
                X = pd.DataFrame({**base, **{k: v[active] for k, v in self._cur(codes, j).items()}})
                model = self.first_models_[c] if t == 0 else self.step_models_[c]
                prior = self.prior_[c][min(t, len(self.prior_[c]) - 1)] if self.prior_match else None
                codes[active, j] = _draw(model, X, rng, prior)
            hist.append(codes)
        rows = [(i, t) for i in range(n_groups) for t in range(sizes[i])]
        out = pd.DataFrame({self.group_col: [ids[i] for i, _ in rows]})
        for j, c in enumerate(self.cols_):
            v = pd.Series([self.values_[c][hist[t][i, j]] for i, t in rows])
            out[c] = v.astype(self.dtypes_[c]) if not (v.isna().any() and self.dtypes_[c].kind in "iu") else v
        return out
