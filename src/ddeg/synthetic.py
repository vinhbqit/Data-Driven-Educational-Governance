"""Synthetic indicator data with the structure of the study instrument.

The generator does not use any value from the survey. It draws three latent school
profiles that differ in context and resources and produces indicators of the same
type and range as the real instrument, so that the full pipeline can be run and
tested without access to the confidential data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GROUPS, INDICATORS


def make_synthetic(n: int = 492, seed: int = 2025) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    profile = rng.choice(3, size=n, p=[0.25, 0.5, 0.25])
    context = np.array([0.25, 0.75, 0.6])[profile] + rng.normal(0, 0.1, n)
    resource = np.array([0.7, 0.85, 0.35])[profile] + rng.normal(0, 0.1, n)
    data = {}

    def pct(level, sd=12):
        return np.clip(100 * level + rng.normal(0, sd, n), 0, 100).round()

    for g in GROUPS:
        for j, col in enumerate(g.columns):
            if g.gid == 1:
                levels = 4 if j != 2 else 3
                data[col] = np.clip(np.round(1 + (levels - 1) * context + rng.normal(0, 0.6, n)), 1, levels)
            elif g.gid in (5, 6):
                data[col] = pct(context, 20)
            elif g.gid in (7, 8):
                data[col] = pct(np.full(n, 0.95), 5)
            elif g.gid == 2:
                data[col] = np.clip(rng.normal(30, 6, n), 5, 45).round(1)
            elif g.gid in (3, 4):
                data[col] = rng.poisson(1.0 if g.gid == 3 else 0.1, n)
            elif g.gid == 9:
                data[col] = pct(0.3 + 0.4 * context, 15)
            elif 10 <= g.gid <= 23 or g.gid == 14:
                data[col] = rng.poisson(np.clip(3 + 6 * context, 0.5, None))
            elif g.gid in (24, 25, 26):
                data[col] = pct(resource, 15)
            elif g.gid in (27, 29):
                data[col] = (rng.random(n) < 0.97).astype(int)
            elif g.gid == 28:
                data[col] = np.where(rng.random(n) < 0.93, 2, 1)
            elif g.gid == 30:
                data[col] = pct(0.4 + 0.3 * resource, 20) if j % 2 else rng.poisson(5, n)
            elif g.gid == 31:
                data[col] = rng.poisson(4, n)
    # reflected indicators (see data/codebook.csv): 100 - % not completing; 50 - head counts
    data["I015"] = 100 - np.clip(rng.normal(1, 1, n), 0, 10).round(1)
    data["I042"] = 50 - np.minimum(rng.poisson(np.clip(3 - 2 * context, 0.2, None)), 50)
    data["I043"] = 50 - np.minimum(rng.poisson(0.2, n), 50)
    df = pd.DataFrame(data)[INDICATORS]
    df.insert(0, "record_id", [f"S{i:04d}" for i in range(1, n + 1)])
    df.insert(1, "school_id", [f"SCH{i:04d}" for i in rng.integers(1, int(n * 0.7), n)])
    return df
