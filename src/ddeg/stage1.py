"""Stage 1: dimension-specific K-Means clustering within each attribute group."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score

from .config import GROUPS, N_INIT, RANDOM_STATE, STAGE1_K_GRID, STAGE1_K_OVERRIDES


def _kmeans(k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)


def silhouette_grid(Z: pd.DataFrame, k_grid=STAGE1_K_GRID) -> pd.DataFrame:
    """Silhouette coefficient of each group for each candidate k."""
    rows = []
    for g in GROUPS:
        X = Z[g.columns].to_numpy()
        row = {"group": g.code, "name": g.name, "n_indicators": X.shape[1]}
        for k in k_grid:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                labels = _kmeans(k).fit_predict(X)
            row[f"k={k}"] = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def select_k(grid: pd.DataFrame, overrides: dict | None = STAGE1_K_OVERRIDES) -> dict[str, int]:
    cols = [c for c in grid.columns if c.startswith("k=")]
    ks = [int(c[2:]) for c in cols]
    chosen = {}
    for _, r in grid.iterrows():
        vals = r[cols].to_numpy(dtype=float)
        best = np.nanmax(vals)
        chosen[r["group"]] = ks[int(np.where(np.isclose(vals, best))[0][0])]
    if overrides:
        chosen.update(overrides)
    return chosen


def fit_stage1(Z: pd.DataFrame, ks: dict[str, int]):
    """Fit one K-Means model per group; return labels (n x 31) and the models."""
    models, labels = {}, {}
    for g in GROUPS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = _kmeans(ks[g.code]).fit(Z[g.columns].to_numpy())
        models[g.code] = m
        labels[g.code] = m.labels_
    return pd.DataFrame(labels, index=Z.index), models


def stage1_summary(Z: pd.DataFrame, labels: pd.DataFrame, grid: pd.DataFrame, ks: dict) -> pd.DataFrame:
    rows = []
    for g in GROUPS:
        lab = labels[g.code]
        score = Z[g.columns].mean(axis=1)
        sizes = lab.value_counts().sort_index()
        means = score.groupby(lab).mean().sort_index()
        k = ks[g.code]
        rows.append({
            "group": g.code, "name": g.name, "k": k,
            "silhouette": float(grid.loc[grid.group == g.code, f"k={k}"].iloc[0]),
            "cluster_sizes": "/".join(str(int(v)) for v in sizes),
            "cluster_mean_scores": "/".join(f"{v:.2f}" for v in means),
        })
    return pd.DataFrame(rows)
