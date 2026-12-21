"""Archetype profiles and between-archetype tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal


def rescale_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Min-max rescale group scores to [0, 1] for display (Table 6 of the article)."""
    span = (scores.max() - scores.min()).replace(0, 1.0)
    return (scores - scores.min()) / span


def profile_table(scores: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    prof = scores.groupby(labels).mean().T
    prof.columns = [f"cluster_{c} (n={int((labels == c).sum())})" for c in prof.columns]
    return prof


def kruskal_tests(scores: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Kruskal-Wallis H per group with epsilon-squared, (H - k + 1) / (n - k)."""
    ks = np.unique(labels)
    n = len(labels)
    rows = []
    for c in scores.columns:
        samples = [scores[c].to_numpy()[labels == k] for k in ks]
        if np.ptp(scores[c].to_numpy()) == 0:
            rows.append({"group": c, "H": np.nan, "p": np.nan, "epsilon2": np.nan})
            continue
        H, p = kruskal(*samples)
        rows.append({"group": c, "H": H, "p": p, "epsilon2": (H - len(ks) + 1) / (n - len(ks))})
    return pd.DataFrame(rows)
