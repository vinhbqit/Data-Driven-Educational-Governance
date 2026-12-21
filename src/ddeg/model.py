"""Fitted two-stage typology model, used for reporting and by the pilot service."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import stage1, stage2
from .archetypes import ARCHETYPE_NAMES, archetype_mapping, relabel
from .config import GROUP_CODES, GROUPS
from .preprocess import IndicatorScaler
from .scores import interpretive_scores


@dataclass
class TypologyModel:
    scaler: IndicatorScaler
    stage1_models: dict
    stage1_k: dict
    encoder: object
    stage2_model: object
    mapping: dict
    reference_profiles: pd.DataFrame = field(default=None)
    score_means: pd.Series = field(default=None)

    @classmethod
    def fit(cls, X: pd.DataFrame, stage1_k: dict | None = None) -> tuple["TypologyModel", dict]:
        scaler = IndicatorScaler().fit(X)
        Z = scaler.transform(X)
        grid = stage1.silhouette_grid(Z)
        ks = stage1_k or stage1.select_k(grid)
        labels, models = stage1.fit_stage1(Z, ks)
        enc = stage2.make_encoder(ks, GROUP_CODES)
        onehot = enc.transform(labels[GROUP_CODES].to_numpy())
        km = stage2.fit_typology(onehot)
        scores = interpretive_scores(X, Z)
        mapping = archetype_mapping(km.labels_, scores)
        arche = relabel(km.labels_, mapping)
        model = cls(scaler, models, ks, enc, km, mapping, scores.groupby(arche).mean(), scores.mean())
        return model, {"Z": Z, "grid": grid, "labels": labels, "onehot": onehot,
                       "scores": scores, "archetype": arche}

    def stage1_labels(self, Z: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({g.code: self.stage1_models[g.code].predict(Z[g.columns].to_numpy())
                             for g in GROUPS}, index=Z.index)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Assign new schools: nearest Stage-1 centroids, then nearest Stage-2 centroid."""
        Z = self.scaler.transform(X, clip=True)
        labels = self.stage1_labels(Z)
        onehot = self.encoder.transform(labels[GROUP_CODES].to_numpy())
        raw = self.stage2_model.predict(onehot)
        arche = relabel(raw, self.mapping)
        dist = self.stage2_model.transform(onehot)
        out = interpretive_scores(X, Z, fill=self.score_means)
        out["archetype"] = arche
        out["archetype_name"] = [ARCHETYPE_NAMES.get(a, str(a)) for a in arche]
        out["distance_to_centroid"] = dist[np.arange(len(raw)), raw]
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "TypologyModel":
        return joblib.load(path)
