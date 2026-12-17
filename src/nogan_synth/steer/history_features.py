"""History features: extra conditioning context for `SequentialAutoregressiveSynthesizer`.

Why: Autofit (the adversary) reports *whole-sequence* giveaways (lag-2/3 autocorrelation, residual
persistence, co-movement, missing counts). A step-by-step generator cannot condition on a whole
sequence, so each finding is turned into a *state feature*: a function of the rows already generated
in the group. The transition model then conditions on it, in training and in sampling alike.

Contract (enforced by tests/steer/test_history_features.py):
- `transform(df)` returns one row per input row, aligned on df's index;
- the value at time t uses rows < t of the same group only (no lookahead): computing on a group
  truncated after t gives the same value at t;
- rows must be in time order within each group (true for real data and for generated frames);
- deterministic; `fit` may learn parameters from training rows only.

Templates are selected by `steering.toml` (see `load_history_features`). New templates go in
`TEMPLATES` with a test.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd


class HistoryFeature:
    group_col = "group_id"

    def fit(self, df: pd.DataFrame) -> "HistoryFeature":
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def _g(self, df: pd.DataFrame):
        return df.groupby(self.group_col, sort=False)


class Lag(HistoryFeature):
    """col at t-k (k >= 2; t-1 is already the base lag context)."""

    def __init__(self, col: str, k: int):
        self.col, self.k, self.name = col, k, f"hist__lag{k}__{col}"

    def transform(self, df):
        return self._g(df)[self.col].shift(self.k).rename(self.name)


class RunningMean(HistoryFeature):
    """Mean of col over rows 0..t-1 of the group: a persistent group-level state."""

    def __init__(self, col: str):
        self.col, self.name = col, f"hist__runmean__{col}"

    def transform(self, df):
        gid = df[self.group_col]
        past = self._g(df)[self.col].shift(1)
        total = past.fillna(0).groupby(gid, sort=False).cumsum()
        count = past.notna().astype(float).groupby(gid, sort=False).cumsum()
        return (total / count.replace(0, np.nan)).rename(self.name)


class Delta(HistoryFeature):
    """The change k steps back, col[t-k] - col[t-k-1] (k=1: the previous step's change).

    k > 1 added for period 3 (session 5b8f10 + per-finding table): real steps reverse the step taken
    2-3 steps earlier (step autocorrelation at lag 2/3: real -0.30/-0.52, steered -0.14/-0.16); a tree
    predicting step changes can only reproduce that if it sees those earlier steps."""

    def __init__(self, col: str, k: int = 1):
        self.col, self.k = col, k
        self.name = f"hist__delta__{col}" if k == 1 else f"hist__delta{k}__{col}"

    def transform(self, df):
        g = self._g(df)[self.col]
        return (g.shift(self.k) - g.shift(self.k + 1)).rename(self.name)


class MissingCount(HistoryFeature):
    """Number of missing col values in rows 0..t-1."""

    def __init__(self, col: str):
        self.col, self.name = col, f"hist__nmissing__{col}"

    def transform(self, df):
        miss = df[self.col].isna().astype(float).groupby(df[self.group_col], sort=False).shift(1)
        return miss.fillna(0).groupby(df[self.group_col], sort=False).cumsum().rename(self.name)


class LagResidual(HistoryFeature):
    """Residual of col at t-1 from a linear fit col ~ partner (fit on training rows):
    how far the group sat off the usual col/partner relation last step."""

    def __init__(self, col: str, partner: str):
        self.col, self.partner = col, partner
        self.name = f"hist__lagres__{col}__{partner}"

    def fit(self, df):
        ok = df[[self.col, self.partner]].dropna()
        self.slope_, self.intercept_ = np.polyfit(ok[self.partner], ok[self.col], 1)
        return self

    def transform(self, df):
        res = df[self.col] - (self.slope_ * df[self.partner] + self.intercept_)
        return res.groupby(df[self.group_col], sort=False).shift(1).rename(self.name)


TEMPLATES = {
    "lag": Lag,
    "running_mean": RunningMean,
    "delta": Delta,
    "missing_count": MissingCount,
    "lag_residual": LagResidual,
}


def load_history_features(path: str | Path) -> list[HistoryFeature]:
    """Build the `[[history]]` entries of a steering TOML. Keys other than `template`,
    `reason` and `source` are the template's arguments."""
    cfg = tomllib.loads(Path(path).read_text())
    out = []
    for e in cfg.get("history", []):
        args = {k: v for k, v in e.items() if k not in ("template", "reason", "source")}
        out.append(TEMPLATES[e["template"]](**args))
    return out
