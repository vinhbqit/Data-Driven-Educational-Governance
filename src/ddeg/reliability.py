"""Internal consistency of multi-indicator groups."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GROUPS


def cronbach_alpha(X: pd.DataFrame) -> float:
    X = X.loc[:, X.std() > 0]
    k = X.shape[1]
    if k < 2:
        return float("nan")
    return k / (k - 1) * (1 - X.var(ddof=1).sum() / X.sum(axis=1).var(ddof=1))


def reliability_table(Z: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"group": g.code, "name": g.name, "n_indicators": len(g.columns),
                          "cronbach_alpha": cronbach_alpha(Z[g.columns]) if len(g.columns) > 1 else np.nan}
                         for g in GROUPS])
