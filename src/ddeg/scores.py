"""Group scores used for interpretation (profiles, tests, composite criteria).

Clustering in Stage 1 operates on the rescaled indicators of each group. For
interpretation, a group is summarised by one score in [0, 1]:

* default: the mean of the group's rescaled indicators;
* G09 (learning outcomes): share of pupils rated 'excellent' or 'good';
* G10-G23 (staff composition, recorded as head counts per category): a
  within-school composition index, so that the score reflects the structure of
  the staff rather than the size of the school. Definitions are listed in
  COMPOSITION_INDICES and in docs/methods.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GROUPS, INDICATORS
from .preprocess import group_scores


def _share(num: pd.Series, den: pd.Series) -> pd.Series:
    den = den.where(den > 0)
    return (num / den).clip(0, 1)


def _sum(X, a, b):
    return X[[f"I{i:03d}" for i in range(a, b + 1)]].sum(axis=1)


def _i(X, i):
    return X[f"I{i:03d}"]


COMPOSITION_INDICES = {
    "G09": "share of pupils rated excellent or good: (I012 + I013) / 100",
    "G10": "managers holding a master's or doctoral degree / all managers",
    "G11": "permanently employed managers / all managers",
    "G12": "managers rated good or excellent against the principal standards / rated managers",
    "G13": "district- or provincial-level core managers / all managers (capped at 1)",
    "G15": "teachers with at least 10 years of service / all teachers",
    "G16": "permanently employed teachers / all teachers",
    "G17": "teachers holding at least a bachelor's degree / all teachers",
    "G18": "teachers trained in a teaching field / all teachers",
    "G19": "teachers above the training standard / all teachers",
    "G20": "teachers rated good or excellent against the professional standards / rated teachers",
    "G21": "teachers in professional grades I or II / graded teachers",
    "G22": "district- or provincial-level core teachers / all teachers (capped at 1)",
    "G23": "percentage of teachers receiving school-level or higher awards / 100",
}


def interpretive_scores(X: pd.DataFrame, Z: pd.DataFrame, fill: pd.Series | None = None) -> pd.DataFrame:
    """X: coded indicators (original units); Z: rescaled indicators.
    ``fill`` supplies values for undefined shares (zero denominators); by default the
    column means of the present sample are used."""
    X = X[INDICATORS].astype(float)
    S = group_scores(Z)
    managers = _sum(X, 19, 23)
    teachers = _sum(X, 36, 38)
    S["G09"] = ((_i(X, 12) + _i(X, 13)) / 100).clip(0, 1)
    S["G10"] = _share(_i(X, 19) + _i(X, 20), managers)
    S["G11"] = _share(_i(X, 24), _sum(X, 24, 25))
    S["G12"] = _share(_i(X, 27) + _i(X, 28), _sum(X, 26, 28))
    S["G13"] = _share(_i(X, 29) + _i(X, 30), managers)
    S["G15"] = _share(_i(X, 34) + _i(X, 35), _sum(X, 32, 35))
    S["G16"] = _share(_i(X, 36), teachers)
    # I042/I043 (college / intermediate qualifications) are stored reflected (50 - count)
    below_bachelor = (50 - _i(X, 42)) + (50 - _i(X, 43))
    S["G17"] = _share(_sum(X, 39, 41), _sum(X, 39, 41) + below_bachelor)
    S["G18"] = 1 - _share(_i(X, 49), _sum(X, 44, 49))
    S["G19"] = _share(_i(X, 52), _sum(X, 50, 52))
    S["G20"] = _share(_i(X, 54) + _i(X, 55), _sum(X, 53, 55))
    S["G21"] = _share(_i(X, 56) + _i(X, 57), _sum(X, 56, 58))
    S["G22"] = _share(_i(X, 59) + _i(X, 60), teachers)
    S["G23"] = (_i(X, 63) / 100).clip(0, 1)
    S = S[[g.code for g in GROUPS]]
    return S.fillna(S.mean() if fill is None else fill)
