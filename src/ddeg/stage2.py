"""Stage 2: meta-clustering of the Stage-1 cluster memberships.

Stage-1 labels are nominal. The main specification represents them as one-hot
indicators (one column per group-cluster combination) and applies K-Means.
Integer-coded labels are kept only as a comparison, because their numeric order
is arbitrary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import OneHotEncoder

from .config import N_INIT, RANDOM_STATE, STAGE2_K, STAGE2_K_GRID


def make_encoder(ks: dict[str, int], columns: list[str]) -> OneHotEncoder:
    cats = [list(range(ks[c])) for c in columns]
    enc = OneHotEncoder(categories=cats, sparse_output=False, handle_unknown="ignore")
    enc.fit(np.zeros((1, len(columns)), dtype=int))
    return enc


def hamming(labels: pd.DataFrame) -> np.ndarray:
    return pairwise_distances(labels.to_numpy(), metric="hamming")


def model_selection(labels: pd.DataFrame, onehot: np.ndarray, k_grid=STAGE2_K_GRID) -> pd.DataFrame:
    D = hamming(labels)
    Xi = labels.to_numpy(dtype=float)
    rows = []
    for k in k_grid:
        b = KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit_predict(onehot)
        a = KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit_predict(Xi)
        rows.append({
            "k": k,
            "silhouette_onehot_euclidean": silhouette_score(onehot, b),
            "silhouette_onehot_hamming": silhouette_score(D, b, metric="precomputed"),
            "sizes_onehot": "/".join(map(str, np.bincount(b))),
            "silhouette_integer_coded": silhouette_score(Xi, a),
            "sizes_integer_coded": "/".join(map(str, np.bincount(a))),
        })
    return pd.DataFrame(rows)


def fit_typology(onehot: np.ndarray, k: int = STAGE2_K) -> KMeans:
    return KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit(onehot)


def alternative_solutions(labels: pd.DataFrame, k: int = STAGE2_K) -> dict[str, np.ndarray]:
    """Comparison partitions: integer-coded K-Means, K-Modes, average-linkage on Hamming."""
    out = {"kmeans_integer_coded": KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE)
           .fit_predict(labels.to_numpy(dtype=float))}
    try:
        from kmodes.kmodes import KModes
        out["kmodes"] = KModes(n_clusters=k, init="Huang", n_init=N_INIT,
                               random_state=RANDOM_STATE).fit_predict(labels.to_numpy())
    except ImportError:  # pragma: no cover
        pass
    D = hamming(labels)
    out["hierarchical_hamming"] = AgglomerativeClustering(
        n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)
    return out
