"""Associations between attribute groups and the overall implementation composite.

The original 'Total' index is the unweighted sum of all rescaled indicators, so
blocks with many indicators dominate it. Three alternative criteria are reported
to separate substantive association from part-whole overlap.
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import pearsonr

from .config import GROUPS, OUTCOME_GROUP
from .preprocess import composite_total


def composite_correlations(Z: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    total = composite_total(Z)
    zs = (scores - scores.mean()) / scores.std(ddof=0)
    rows = []
    for g in GROUPS:
        s = scores[g.code]
        loo = total - Z[g.columns].sum(axis=1)
        eq = zs.drop(columns=[g.code]).mean(axis=1)
        r_t, p_t = pearsonr(s, total)
        r_l, p_l = pearsonr(s, loo)
        r_e, p_e = pearsonr(s, eq)
        if g.code != OUTCOME_GROUP:
            r_o, p_o = pearsonr(s, scores[OUTCOME_GROUP])
        else:
            r_o = p_o = float("nan")
        rows.append({"group": g.code, "name": g.name, "n_indicators": len(g.columns),
                     "r_total": r_t, "p_total": p_t, "r_total_leave_one_out": r_l, "p_leave_one_out": p_l,
                     "r_equal_weight": r_e, "p_equal_weight": p_e,
                     f"r_{OUTCOME_GROUP}": r_o, f"p_{OUTCOME_GROUP}": p_o})
    return pd.DataFrame(rows)
