"""Robustness diagnostics for the Stage-2 typology."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import silhouette_score

from .config import N_INIT, RANDOM_STATE, STAGE2_K


def relabelling_invariance(labels: pd.DataFrame, reference: np.ndarray, n_rep: int = 100,
                           k: int = STAGE2_K, seed: int = 0) -> np.ndarray:
    """ARI between the integer-coded solution and solutions obtained after randomly
    permuting the Stage-1 label codes. Values far below 1 show that integer coding
    makes the result depend on arbitrary label numbers."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        L = labels.copy()
        for c in L.columns:
            perm = rng.permutation(int(L[c].max()) + 1)
            L[c] = perm[L[c].to_numpy()]
        lab = KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit_predict(L.to_numpy(dtype=float))
        out.append(ari(reference, lab))
    return np.asarray(out)


def initialisation_stability(X: np.ndarray, reference: np.ndarray, n_rep: int = 100,
                             k: int = STAGE2_K) -> np.ndarray:
    return np.asarray([ari(reference, KMeans(k, n_init=1, random_state=s).fit_predict(X))
                       for s in range(n_rep)])


def subsample_stability(X: np.ndarray, reference: np.ndarray, n_rep: int = 100,
                        frac: float = 0.8, k: int = STAGE2_K, seed: int = 1) -> np.ndarray:
    """Refit on random subsamples, assign all cases to the nearest centroid, compare."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    out = []
    for _ in range(n_rep):
        idx = rng.choice(n, int(frac * n), replace=False)
        m = KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X[idx])
        out.append(ari(reference, m.predict(X)))
    return np.asarray(out)


def agreement_matrix(partitions: dict[str, np.ndarray]) -> pd.DataFrame:
    keys = list(partitions)
    return pd.DataFrame([[ari(partitions[a], partitions[b]) for b in keys] for a in keys],
                        index=keys, columns=keys)


def summarise(name: str, values: np.ndarray) -> dict:
    return {"diagnostic": name, "mean_ARI": float(np.mean(values)), "sd_ARI": float(np.std(values)),
            "min_ARI": float(np.min(values)), "n": int(len(values))}


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    return float(silhouette_score(X, labels))
