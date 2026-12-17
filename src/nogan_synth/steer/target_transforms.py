"""Target transforms: what the transition model predicts for a column (steering, `[[target]]` in
steering.toml).

Why: the transition tree draws a real *value* from a leaf at every step, so leaf-width noise lands on the
level each step. For smooth, persistent columns that breaks persistence and co-movement (measured:
james/lucas residual persistence 0.73-0.78 synthetic vs 0.94-0.97 real; james-lucas step co-movement 0.67
vs 0.94, docs/day3-decisions.md). Predicting the *change* puts the leaf noise on the small innovation
instead, so persistence holds by construction.

`StepChange(col, partner=None)`: the tree predicts
    col_t - col_{t-1} - beta * (partner_t - partner_{t-1})
(beta = 0 without a partner, i.e. a plain step change; with one, beta is the least-squares slope of
col's step on partner's step in the training transitions, so the target is the change of col's residual
from partner). Sampling rebuilds col_t from col_{t-1}, the partner's rebuilt level and the drawn target,
then snaps to the column's value grid and clips to its training range.

Missing values: where col_{t-1} is missing the target is the *level* col_t itself (the tree sees the missing lag
among its inputs, so it learns both regimes) and sampling restarts the group on a drawn level; a missing partner
step counts as 0 (beta is fit on observed partner steps only: jacob is 80% missing). Without this a missing value stayed missing for the rest of the group (P4 gate: mary 70% NaN,
accuracy 0.905 -> 0.775).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

LAG = "lag__"  # sequential.LAG_PREFIX (not imported: avoid a cycle)


def _grid_decimals(x: pd.Series) -> int:
    x = x.dropna().to_numpy(float)
    for d in range(7):
        if np.allclose(np.round(x, d), x):
            return d
    return 6


class StepChange:
    def __init__(self, col: str, partner: str | None = None):
        self.col, self.partner = col, partner
        self.name = f"step__{col}" + (f"__{partner}" if partner else "")

    def _steps(self, trans: pd.DataFrame):
        dc = trans[self.col] - trans[LAG + self.col]
        dp = trans[self.partner] - trans[LAG + self.partner] if self.partner else 0.0 * dc
        return dc, dp  # dp may be missing: fit uses observed steps only, forward/inverse count it as 0

    def fit(self, trans: pd.DataFrame) -> "StepChange":
        dc, dp = self._steps(trans)
        ok = dc.notna() & dp.notna()
        self.beta_ = float(np.polyfit(dp[ok], dc[ok], 1)[0]) if self.partner and dp[ok].std() > 0 else 0.0
        self.lo_, self.hi_ = trans[self.col].min(), trans[self.col].max()
        self.decimals_ = _grid_decimals(trans[self.col])
        return self

    def forward(self, trans: pd.DataFrame) -> pd.Series:
        """Raw transition frame (levels) -> the target the tree is fit on."""
        dc, dp = self._steps(trans)
        return (dc - self.beta_ * dp.fillna(0.0)).where(trans[LAG + self.col].notna(), trans[self.col])

    def inverse(self, target: pd.Series, lag: pd.DataFrame, levels: pd.DataFrame) -> pd.Series:
        """Drawn target + previous levels (``lag``, unprefixed) + this step's rebuilt levels -> col_t."""
        dp = (levels[self.partner] - lag[self.partner]).fillna(0.0) if self.partner else 0.0
        x = (lag[self.col] + target + self.beta_ * dp).where(lag[self.col].notna(), target)
        return x.round(self.decimals_).clip(self.lo_, self.hi_)


TEMPLATES = {"step_change": StepChange}


def load_target_transforms(path: str | Path) -> list[StepChange]:
    cfg = tomllib.loads(Path(path).read_text())
    out = []
    for e in cfg.get("target", []):
        args = {k: v for k, v in e.items() if k not in ("template", "reason", "source")}
        out.append(TEMPLATES[e["template"]](**args))
    return out
