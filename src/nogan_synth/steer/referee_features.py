"""Referee features: frozen whole-sequence statistics for the judges (CI gate, TabPFN referee).

Why: the adversary (Autofit) finds giveaways only after engineering features for them (2-step
autocorrelation, within-group co-movement, ...). A judge that sees only raw positions + baseline
aggregates may not register a fix that targets them. Each finding the defender answers is frozen here, so
every later judge scores it, whether or not the next Autofit session happens to rebuild it.

Contract (tests/steer/test_referee_features.py): `compute(df)` takes long-format rows (time order within
each group) and returns one value per group, indexed by group id; deterministic; independent of the order
of groups. Unlike history features these may use the whole sequence.
Selected by `[[referee]]` entries in steering.toml (`load_referee_features`).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

GROUP = "group_id"


def _per_group(df: pd.DataFrame, fn) -> pd.Series:
    return df.groupby(GROUP, sort=False).apply(fn, include_groups=False)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


class RefereeFeature:
    def fit(self, df: pd.DataFrame) -> "RefereeFeature":
        """Optional: learn parameters on the real side, then apply the same to every side."""
        return self

    def compute(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError


class Acf(RefereeFeature):
    """Within-group autocorrelation of col at lag k; ``step=True``: of its step changes (period 3: real
    steps reverse the step 2-3 back, lag-3 step autocorrelation real -0.52 vs steered -0.16)."""

    def __init__(self, col: str, k: int, step: bool = False):
        self.col, self.k, self.step = col, k, step
        self.name = f"ref__{'dacf' if step else 'acf'}{k}__{col}"

    def compute(self, df):
        k = self.k

        def one(g):
            x = g[self.col].to_numpy(float)
            x = np.diff(x) if self.step else x
            return _corr(x[:-k], x[k:]) if len(x) > k else np.nan

        return _per_group(df, one).rename(self.name)


class Corr(RefereeFeature):
    """Within-group correlation of col and partner (levels)."""

    def __init__(self, col: str, partner: str):
        self.col, self.partner, self.name = col, partner, f"ref__corr__{col}__{partner}"

    def compute(self, df):
        return _per_group(df, lambda g: _corr(g[self.col].to_numpy(float),
                                              g[self.partner].to_numpy(float))).rename(self.name)


class DiffCorr(RefereeFeature):
    """Within-group correlation of col and partner step changes (co-movement)."""

    def __init__(self, col: str, partner: str):
        self.col, self.partner, self.name = col, partner, f"ref__dcorr__{col}__{partner}"

    def compute(self, df):
        return _per_group(df, lambda g: _corr(np.diff(g[self.col].to_numpy(float)),
                                              np.diff(g[self.partner].to_numpy(float)))).rename(self.name)


class ResidualAcf(RefereeFeature):
    """Lag-1 autocorrelation of col's residual from a pooled linear fit col ~ partner (fit on the rows
    being judged): does the group stay off the usual relation for several steps?"""

    def __init__(self, col: str, partner: str):
        self.col, self.partner, self.name = col, partner, f"ref__resacf__{col}__{partner}"

    def fit(self, df):
        ok = df[[self.col, self.partner]].dropna()
        self.coef_ = np.polyfit(ok[self.partner], ok[self.col], 1)
        return self

    def compute(self, df):
        if not hasattr(self, "coef_"):
            self.fit(df)
        slope, icpt = self.coef_
        res = (df[self.col] - (slope * df[self.partner] + icpt)).rename("_res")
        tmp = pd.concat([df[GROUP], res], axis=1)
        return _per_group(tmp, lambda g: _corr(g["_res"].to_numpy(float)[:-1],
                                               g["_res"].to_numpy(float)[1:])).rename(self.name)


class AbsDiff(RefereeFeature):
    """Mean absolute change of col over k steps."""

    def __init__(self, col: str, k: int):
        self.col, self.k, self.name = col, k, f"ref__absdiff{k}__{col}"

    def compute(self, df):
        k = self.k
        return _per_group(df, lambda g: float(np.nanmean(np.abs(
            g[self.col].to_numpy(float)[k:] - g[self.col].to_numpy(float)[:-k])))
            if len(g) > k else np.nan).rename(self.name)


class ConstFrac(RefereeFeature):
    """Share of steps where col does not change."""

    def __init__(self, col: str):
        self.col, self.name = col, f"ref__constfrac__{col}"

    def compute(self, df):
        return _per_group(df, lambda g: float(np.mean(np.diff(g[self.col].to_numpy(float)) == 0))
                          if len(g) > 1 else np.nan).rename(self.name)


class NMissing(RefereeFeature):
    """Number of missing col values in the group."""

    def __init__(self, col: str):
        self.col, self.name = col, f"ref__nmissing__{col}"

    def compute(self, df):
        return df[self.col].isna().groupby(df[GROUP], sort=False).sum().astype(float).rename(self.name)


class CatEta(RefereeFeature):
    """Within-group eta² of numeric col explained by the levels of categorical cat: share of col's variance
    inside the group that lies between cat's levels (P4 Autofit 03de87 `010_cat_num_eta`)."""

    def __init__(self, col: str, cat: str):
        self.col, self.cat, self.name = col, cat, f"ref__eta__{col}__{cat}"

    def compute(self, df):
        def one(g):
            x = g[self.col].to_numpy(float)
            ok = ~np.isnan(x)
            x, c = x[ok], g[self.cat].astype(str).to_numpy()[ok]
            if len(x) < 3 or x.var() == 0:
                return np.nan
            between = sum((c == v).sum() * (x[c == v].mean() - x.mean()) ** 2 for v in np.unique(c))
            return float(between / (len(x) * x.var()))

        return _per_group(df, one).rename(self.name)


TEMPLATES = {
    "acf": Acf,
    "corr": Corr,
    "diff_corr": DiffCorr,
    "residual_acf": ResidualAcf,
    "abs_diff": AbsDiff,
    "const_frac": ConstFrac,
    "n_missing": NMissing,
    "cat_eta": CatEta,
}


def load_referee_features(path: str | Path) -> list[RefereeFeature]:
    """Build the `[[referee]]` entries of a steering TOML (args as for history features)."""
    cfg = tomllib.loads(Path(path).read_text())
    out = []
    for e in cfg.get("referee", []):
        args = {k: v for k, v in e.items() if k not in ("template", "reason", "source")}
        out.append(TEMPLATES[e["template"]](**args))
    return out


def compute_all(df: pd.DataFrame, feats: list[RefereeFeature]) -> pd.DataFrame:
    """One row per group (indexed by group id, first-appearance order), one column per feature."""
    return pd.concat([f.compute(df) for f in feats], axis=1) if feats else pd.DataFrame()
