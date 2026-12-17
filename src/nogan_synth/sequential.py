"""Sequential (panel/longitudinal) synthesis: wraps either
`AutoregressiveSynthesizer` or `NoGANSynthesizer` -- both are otherwise
flat/i.i.d.-row methods -- to generate variable-length groups of rows
(``group_id`` + an implicit time order within each group) instead of
independent rows.

Design: a real sequence is (row_0, row_1, ..., row_{T-1}) for a group.
Row_0 has no history, so it's modeled like a flat dataset (an
`AutoregressiveSynthesizer`/`NoGANSynthesizer` fit on just the first row of
every group). Every row_t (t>0) is modeled as a function of row_{t-1}
("lag-1"): a second synthesizer is fit on a *transition frame* built by
pairing each row with its predecessor within the same group (lag columns
prefixed ``lag__``), so the same tree-conditioning / kernel-blend machinery
each synthesizer already has does the work -- this module only supplies the
lag columns as fixed, already-known predictors:

- `AutoregressiveSynthesizer.sample(given=lag_df)` (added in autoreg_synth.py)
  treats the lag columns as a given prefix of `order_` and only generates
  the rest via its existing per-column CART chain.
- `NoGANSynthesizer.sample(seeds=...)` (added in synthesizer.py) is instead
  driven by 1-nearest-neighbor lookup (in lag-column embedding space) from
  the given lag context to a real transition row, then blends from that
  row's own kernel window as usual -- "snap to the closest analogous real
  transition, then kernel-blend its outcome."

Sequence length is bootstrap-sampled from the real per-group row-count
distribution (no explicit length model); `group_id` is freshly generated
(random hex, not reused from real data) since it carries no distributional
signal of its own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .autoreg_synth import AutoregressiveSynthesizer, greedy_association_order
from .embeddings import resolve_embedding
from .synthesizer import NoGANSynthesizer

LAG_PREFIX = "lag__"


def _lag_cols(cols: list[str]) -> list[str]:
    return [f"{LAG_PREFIX}{c}" for c in cols]


def _initial_frame(df: pd.DataFrame, group_col: str, cols: list[str]) -> pd.DataFrame:
    return df.groupby(group_col, sort=False)[cols].first().reset_index(drop=True)


def _transition_frame(df: pd.DataFrame, group_col: str, cols: list[str]) -> pd.DataFrame:
    """One row per (t-1 -> t) real transition, lag columns + current columns."""
    prev = df.groupby(group_col, sort=False)[cols].shift(1)
    same_group = df[group_col] == df[group_col].shift(1)
    trans = pd.concat([prev.add_prefix(LAG_PREFIX), df[cols]], axis=1)
    return trans[same_group].reset_index(drop=True)


def _group_id(n: int, rng: np.random.Generator, width: int = 8) -> np.ndarray:
    # insertion-ordered dict, not a set: set order of strings depends on PYTHONHASHSEED, which made
    # ids and row order differ between processes for the same random_state
    ids: dict[str, None] = {}
    while len(ids) < n:
        ids.update(dict.fromkeys(rng.bytes(4).hex() for _ in range(n - len(ids))))
    return np.array(list(ids)[:n])


def _draw_full(full: dict, rng: np.random.Generator) -> np.ndarray:
    """One draw per row from TabPFN's regressor output_type="full": a bar distribution (logits over
    bins between ``borders``) -> pick a bin by its probability, then a uniform point inside it."""
    logits = np.asarray(full["logits"], float)
    borders = np.asarray(full["borders"], float)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    cdf = p.cumsum(axis=1)
    b = (cdf < rng.random((len(p), 1))).sum(axis=1).clip(0, p.shape[1] - 1)
    lo, hi = borders[b], borders[b + 1]
    lo, hi = np.where(np.isfinite(lo), lo, hi), np.where(np.isfinite(hi), hi, lo)  # open outer bins
    return lo + rng.random(len(p)) * (hi - lo)


class SequentialAutoregressiveSynthesizer(BaseEstimator):
    """`AutoregressiveSynthesizer`, group-and-lag aware. Same
    `min_samples_leaf`/`max_depth` knobs, applied to both the initial-row
    and transition models.

    ``history_features`` (steering, see ``nogan_synth.steer``): extra
    conditioning context for the transition model beyond lag-1, each a
    function of the group's earlier rows only (lag-k, running mean, last
    residual, ...). Rationale: the lag-1 chain is memoryless beyond one step,
    and the day-1 adversary (Autofit) separated real from synthetic groups on
    exactly that -- persistence and 2-3-step structure. With features given,
    they are computed on the real sequences for fitting and recomputed on the
    rows generated so far at every sampling step.
    """

    def __init__(
        self,
        group_col: str = "group_id",
        min_samples_leaf: int = 2,
        max_depth: int | None = None,
        random_state: int | None = None,
        history_features: list = (),
        target_transforms: list = (),
        tabpfn_cols: list = (),
        predictor: str = "tree",
        n_estimators: int = 20,
        max_features: float | str | None = None,
        length_feature: bool = False,
    ):
        self.group_col = group_col
        # length_feature: the first-row tree draws the group length jointly with row 0 (a real length from a
        # leaf) and every transition tree is conditioned on it. Why: length predicts content from step 0
        # (james/emily/lucas step-0 TVD long vs short groups 0.61-0.72), so length-blind content drifts at late
        # steps, where only long groups remain (docs/day3-decisions.md, 2026-12-11).
        self.length_feature = length_feature
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.random_state = random_state
        self.history_features = history_features
        self.target_transforms = target_transforms
        self.tabpfn_cols = tabpfn_cols
        self.predictor = predictor
        self.n_estimators = n_estimators
        self.max_features = max_features

    def _ar(self, **kw) -> AutoregressiveSynthesizer:
        return AutoregressiveSynthesizer(
            min_samples_leaf=self.min_samples_leaf, max_depth=self.max_depth,
            random_state=self.random_state, predictor=self.predictor,
            n_estimators=self.n_estimators, max_features=self.max_features, **kw,
        )

    def _history(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [f.transform(df) for f in self.history_features]
        return pd.concat(cols, axis=1) if cols else pd.DataFrame(index=df.index)

    def fit(self, X: pd.DataFrame) -> "SequentialAutoregressiveSynthesizer":
        self.cols_ = [c for c in X.columns if c != self.group_col]
        self.group_sizes_ = X.groupby(self.group_col, sort=False).size().to_numpy()

        lens = X.groupby(self.group_col, sort=False)[self.group_col].transform("size")
        init_cols = self.cols_ + (["_len"] if self.length_feature else [])
        init_df = _initial_frame(X.assign(_len=lens), self.group_col, init_cols)
        self.init_model_ = self._ar().fit(init_df)

        for f in self.history_features:
            f.group_col = self.group_col
            f.fit(X)
        hist = self._history(X)
        self.hist_cols_ = list(hist.columns)
        same_group = X[self.group_col] == X[self.group_col].shift(1)
        trans_df = pd.concat(
            [_transition_frame(X, self.group_col, self.cols_),
             hist[same_group.to_numpy()].reset_index(drop=True)],
            axis=1,
        )
        # target transforms (steering): the tree predicts e.g. a step change instead of the level;
        # all forwards are computed from the raw levels before any column is replaced
        fwd = {tt.col: tt.fit(trans_df).forward(trans_df) for tt in self.target_transforms}
        for c, v in fwd.items():
            trans_df[c] = v
        self._inverse_order = self._resolve_order()
        lag_cols = _lag_cols(self.cols_)
        context = lag_cols + self.hist_cols_
        if self.length_feature:
            trans_df["_len"] = lens[same_group.to_numpy()].to_numpy()
            context = context + ["_len"]
        target_order = greedy_association_order(trans_df[self.cols_], self.cols_)
        for tt in self._inverse_order:  # a partner is generated before the column that follows it
            if tt.partner and target_order.index(tt.partner) > target_order.index(tt.col):
                target_order.remove(tt.col)
                target_order.insert(target_order.index(tt.partner) + 1, tt.col)
        # hybrid (tabpfn_cols): these columns are drawn first at each step from TabPFN's full predictive
        # distribution (smooth, not copied cells), conditioned on the context and the TabPFN columns before
        # them; the tree generates the rest given them. Why: a tree draws a real value from a leaf, so it
        # cannot reproduce joint multi-lag dynamics without hand-made inputs (docs/day3-decisions.md).
        tab = [c for c in target_order if c in set(self.tabpfn_cols)]
        tab = [c for c in self.tabpfn_cols if c in tab]  # caller's order (partners first)
        target_order = tab + [c for c in target_order if c not in tab]
        self.tabpfn_models_ = {}
        for i, c in enumerate(tab):
            from tabpfn_client import TabPFNRegressor

            X = trans_df[context + tab[:i]].apply(pd.to_numeric, errors="coerce")
            ok = trans_df[c].notna().to_numpy()
            self.tabpfn_models_[c] = TabPFNRegressor().fit(X[ok], trans_df[c].to_numpy(float)[ok])
        self._tab_order = tab
        self.trans_model_ = self._ar(order=context + target_order).fit(
            trans_df[context + self.cols_]
        )

        return self

    def _resolve_order(self) -> list:
        """Inverse order: a transform runs after its partner's level is rebuilt."""
        todo, done, order = list(self.target_transforms), set(), []
        transformed = {tt.col for tt in todo}
        while todo:
            ready = [tt for tt in todo if not tt.partner or tt.partner not in transformed or tt.partner in done]
            if not ready:
                raise ValueError("cyclic partners in target transforms")
            for tt in ready:
                todo.remove(tt)
                done.add(tt.col)
                order.append(tt)
        return order

    def _history_for_next(self, frames: list[pd.DataFrame], ids: np.ndarray, t: int) -> pd.DataFrame:
        """History features for step t of groups ``ids``: append a placeholder row at t
        (values unknown) and read the features there -- valid because each feature
        only uses rows < t (tested in tests/steer)."""
        past = pd.concat(frames, ignore_index=True)
        past = past[past[self.group_col].isin(ids)]
        nxt = pd.DataFrame({self.group_col: ids, "_t": t})
        seq = pd.concat([past, nxt], ignore_index=True).sort_values(
            [self.group_col, "_t"], kind="stable"
        )
        h = self._history(seq.drop(columns="_t"))
        h = h.loc[seq.index[seq["_t"].to_numpy() == t]]
        h.index = seq.loc[h.index, self.group_col].to_numpy()
        return h.loc[ids].reset_index(drop=True)

    def sample(self, n_groups: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        sizes = rng.choice(self.group_sizes_, size=n_groups)
        group_ids = _group_id(n_groups, rng)

        rows = self.init_model_.sample(n_groups)
        if self.length_feature:  # drawn jointly with row 0 (a real training length from the leaf)
            sizes = rows.pop("_len").round().astype(int).to_numpy()
        rows.insert(0, self.group_col, group_ids)
        rows.insert(1, "_t", 0)
        frames = [rows]

        active = np.arange(n_groups)
        cur = rows[self.cols_].reset_index(drop=True)
        t = 1
        while True:
            active = active[sizes[active] > t]
            if len(active) == 0:
                break
            given = cur.iloc[active].reset_index(drop=True).add_prefix(LAG_PREFIX)
            if self.length_feature:
                given["_len"] = sizes[active]
            if self.hist_cols_:
                h = self._history_for_next(frames, group_ids[active], t)
                given = pd.concat([given, h[self.hist_cols_]], axis=1)
            for c in self._tab_order:
                X = given.apply(pd.to_numeric, errors="coerce")
                given[c] = _draw_full(self.tabpfn_models_[c].predict(X, output_type="full"), rng)
            step = self.trans_model_.sample(given=given)
            step = step[self.cols_].reset_index(drop=True)
            if self.target_transforms:
                lag = cur.iloc[active].reset_index(drop=True)
                drawn = step.copy()
                for tt in self._inverse_order:
                    step[tt.col] = tt.inverse(drawn[tt.col], lag, step)
            out_step = step.copy()
            out_step.insert(0, self.group_col, group_ids[active])
            out_step.insert(1, "_t", t)
            frames.append(out_step)
            cur.iloc[active] = step.to_numpy()
            t += 1

        out = pd.concat(frames, ignore_index=True)
        out = out.sort_values([self.group_col, "_t"], kind="stable").drop(columns="_t")
        return out.reset_index(drop=True)[[self.group_col] + self.cols_]


class SequentialNoGANSynthesizer(BaseEstimator):
    """`NoGANSynthesizer`, group-and-lag aware -- same idea as
    `SequentialAutoregressiveSynthesizer` but each transition step snaps to
    the nearest real (lag -> current) example (1-NN in lag-embedding space)
    and kernel-blends from there, instead of tree-conditioning.
    """

    def __init__(
        self,
        group_col: str = "group_id",
        embedding: str | object = "onehot",
        jitter: float = 0.1,
        n_neighbors: int = 30,
        no_blend: list[str] = (),
        cat_resample: str = "copy",
        cat_swap_frac: float = 1.0,
        random_state: int | None = None,
    ):
        self.group_col = group_col
        self.embedding = embedding
        self.jitter = jitter
        self.n_neighbors = n_neighbors
        self.no_blend = no_blend
        self.cat_resample = cat_resample
        self.cat_swap_frac = cat_swap_frac
        self.random_state = random_state

    def fit(self, X: pd.DataFrame) -> "SequentialNoGANSynthesizer":
        self.cols_ = [c for c in X.columns if c != self.group_col]
        self.group_sizes_ = X.groupby(self.group_col, sort=False).size().to_numpy()

        init_df = _initial_frame(X, self.group_col, self.cols_)
        self.init_model_ = NoGANSynthesizer(
            embedding=self.embedding, jitter=self.jitter, n_neighbors=self.n_neighbors,
            no_blend=self.no_blend, cat_resample=self.cat_resample,
            cat_swap_frac=self.cat_swap_frac, random_state=self.random_state,
        ).fit(init_df)

        trans_df = _transition_frame(X, self.group_col, self.cols_)
        lag_cols = _lag_cols(self.cols_)
        self.trans_model_ = NoGANSynthesizer(
            embedding=self.embedding, jitter=self.jitter, n_neighbors=self.n_neighbors,
            no_blend=self.no_blend, cat_resample=self.cat_resample,
            cat_swap_frac=self.cat_swap_frac, random_state=self.random_state,
        ).fit(trans_df[lag_cols + self.cols_])

        self.lag_embedding_ = resolve_embedding(self.embedding)
        self.lag_embedding_.fit(trans_df[lag_cols])
        self.lag_train_z_ = self.lag_embedding_.transform(trans_df[lag_cols])
        self.lag_cols_ = lag_cols

        return self

    def _nearest_seeds(self, given_lag: pd.DataFrame) -> np.ndarray:
        from sklearn.neighbors import NearestNeighbors

        z = self.lag_embedding_.transform(given_lag)
        _, idx = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(self.lag_train_z_).kneighbors(z)
        return idx[:, 0]

    def sample(self, n_groups: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        sizes = rng.choice(self.group_sizes_, size=n_groups)
        group_ids = _group_id(n_groups, rng)

        rows = self.init_model_.sample(n_groups)
        rows.insert(0, self.group_col, group_ids)
        rows.insert(1, "_t", 0)
        frames = [rows]

        active = np.arange(n_groups)
        cur = rows[self.cols_].reset_index(drop=True)
        t = 1
        while True:
            active = active[sizes[active] > t]
            if len(active) == 0:
                break
            given_lag = cur.iloc[active].reset_index(drop=True)
            given_lag.columns = self.lag_cols_
            seeds = self._nearest_seeds(given_lag)
            step = self.trans_model_.sample(seeds=seeds)
            step = step[self.cols_].reset_index(drop=True)
            out_step = step.copy()
            out_step.insert(0, self.group_col, group_ids[active])
            out_step.insert(1, "_t", t)
            frames.append(out_step)
            cur.iloc[active] = step.to_numpy()
            t += 1

        out = pd.concat(frames, ignore_index=True)
        out = out.sort_values([self.group_col, "_t"], kind="stable").drop(columns="_t")
        return out.reset_index(drop=True)[[self.group_col] + self.cols_]
