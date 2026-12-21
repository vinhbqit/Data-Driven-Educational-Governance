"""Exploratory single-stage solution reported in the project report.

The archetypes first reported in the project report were obtained by K-Means
(k = 3) on the first two principal components of z-standardised group scores
(31 group scores plus the composite total, each rescaled to [0, 1]). The function
reproduces that procedure so that its convergence with the two-stage typology can
be quantified. It is not the main analysis of the article.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import N_INIT, RANDOM_STATE


def legacy_typology(table: pd.DataFrame, k: int = 3):
    X = table.select_dtypes("number").astype(float)
    X = X.fillna(X.mean())
    for c in X.columns:
        lo, hi = X[c].min(), X[c].max()
        if not (lo >= 0 and hi <= 1) and hi > lo:
            X[c] = (X[c] - lo) / (hi - lo)
    pcs = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
    labels = KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit_predict(pcs)
    return labels, float(silhouette_score(pcs, labels))
