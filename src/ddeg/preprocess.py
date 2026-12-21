"""Imputation, min-max rescaling and group scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GROUPS, INDICATORS


class IndicatorScaler:
    """Mean imputation followed by column-wise min-max rescaling to [0, 1].

    Columns whose observed values already lie in [0, 1] are left on their
    original scale, which reproduces the rule used in the original analysis.
    Statistics are learned on the reference sample and re-used for new schools;
    transformed values of new schools are clipped to [0, 1].
    """

    def fit(self, X: pd.DataFrame) -> "IndicatorScaler":
        X = X[INDICATORS].astype(float)
        self.means_ = X.mean()
        Xf = X.fillna(self.means_)
        self.min_ = Xf.min()
        self.max_ = Xf.max()
        self.passthrough_ = (self.min_ >= 0) & (self.max_ <= 1)
        return self

    def transform(self, X: pd.DataFrame, clip: bool = False) -> pd.DataFrame:
        X = X[INDICATORS].astype(float).fillna(self.means_)
        span = (self.max_ - self.min_).replace(0, 1.0)
        Z = (X - self.min_) / span
        Z.loc[:, self.passthrough_] = X.loc[:, self.passthrough_]
        if clip:
            Z = Z.clip(0.0, 1.0)
        return Z

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def group_scores(Z: pd.DataFrame) -> pd.DataFrame:
    """Unweighted mean of the rescaled indicators of each attribute group."""
    return pd.DataFrame({g.code: Z[g.columns].mean(axis=1) for g in GROUPS}, index=Z.index)


def composite_total(Z: pd.DataFrame) -> pd.Series:
    """Unweighted sum of all rescaled indicators (the 'Total' index of the report)."""
    return Z[INDICATORS].sum(axis=1)
