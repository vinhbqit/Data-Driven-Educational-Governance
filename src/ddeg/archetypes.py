"""Stable, interpretable numbering of the K-Means archetypes.

K-Means cluster indices are arbitrary. For reporting, clusters are re-indexed
so that the numbering used in the article is reproducible:
  0 = least favourable student context (lowest CONTEXT_GROUP score),
  2 = lowest resource score among the remaining clusters,
  1 = the remaining cluster.
The rule is specific to k = 3 and is applied only after clustering.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONTEXT_GROUP, RESOURCE_GROUPS


def archetype_mapping(labels: np.ndarray, scores: pd.DataFrame) -> dict[int, int]:
    prof = scores.groupby(labels).mean()
    ids = list(prof.index)
    if len(ids) != 3:
        return {i: i for i in ids}
    c0 = prof[CONTEXT_GROUP].idxmin()
    rest = [i for i in ids if i != c0]
    res = prof.loc[rest, list(RESOURCE_GROUPS)].mean(axis=1)
    c2 = res.idxmin()
    c1 = [i for i in rest if i != c2][0]
    return {c0: 0, c1: 1, c2: 2}


def relabel(labels: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    return np.vectorize(mapping.get)(labels)


ARCHETYPE_NAMES = {
    0: "Disadvantaged context, adequately resourced",
    1: "Comprehensive high performers",
    2: "Resource-constrained, formally compliant",
}
