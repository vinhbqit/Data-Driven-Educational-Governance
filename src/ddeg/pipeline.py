"""End-to-end analysis: writes every table reported in the article to ``out_dir``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari

from . import __version__, robustness, stage1, stage2
from .archetypes import ARCHETYPE_NAMES, relabel
from .composite import composite_correlations
from .config import GROUP_CODES, INDICATORS, STAGE2_K
from .legacy import legacy_typology
from .model import TypologyModel
from .profiles import kruskal_tests, profile_table
from .reliability import reliability_table


def read_indicators(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_excel(path) if path.suffix in {".xlsx", ".xls"} else pd.read_csv(path)
    missing = [c for c in INDICATORS if c not in df.columns]
    if missing:
        raise ValueError(f"{len(missing)} indicator columns missing, e.g. {missing[:3]}")
    return df


def run(indicators: str | Path, out_dir: str | Path, legacy_scores: str | Path | None = None,
        model_path: str | Path | None = None, n_rep: int = 100) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = read_indicators(indicators)
    X = df[INDICATORS]

    model, fit = TypologyModel.fit(X)
    Z, grid, labels, onehot, scores, arche = (fit[k] for k in
                                               ("Z", "grid", "labels", "onehot", "scores", "archetype"))
    if model_path:
        model.save(model_path)

    # Stage 1
    grid.round(4).to_csv(out / "table4_stage1_silhouettes.csv", index=False)
    stage1.stage1_summary(Z, labels, grid, model.stage1_k).to_csv(out / "stage1_selected_solutions.csv", index=False)

    # Stage 2 and alternatives
    sel = stage2.model_selection(labels[GROUP_CODES], onehot)
    sel.round(4).to_csv(out / "stage2_model_selection.csv", index=False)
    alts = stage2.alternative_solutions(labels[GROUP_CODES])
    partitions = {"kmeans_onehot": arche, **alts}

    # Profiles (Table 6) and tests
    profile_table(scores, arche).round(3).to_csv(out / "table6_archetype_profiles.csv")
    kruskal_tests(scores, arche).round(4).to_csv(out / "archetype_kruskal_wallis.csv", index=False)

    # Robustness (Table 5)
    integer = alts["kmeans_integer_coded"]
    rows = [
        robustness.summarise("relabelling of Stage-1 codes, integer-coded labels",
                             robustness.relabelling_invariance(labels[GROUP_CODES], integer, n_rep)),
        robustness.summarise("random initialisations, integer-coded labels",
                             robustness.initialisation_stability(labels[GROUP_CODES].to_numpy(float), integer, n_rep)),
        robustness.summarise("random initialisations, one-hot labels",
                             robustness.initialisation_stability(onehot, model.stage2_model.labels_, n_rep)),
        robustness.summarise("80% subsamples, integer-coded labels",
                             robustness.subsample_stability(labels[GROUP_CODES].to_numpy(float), integer, n_rep)),
        robustness.summarise("80% subsamples, one-hot labels",
                             robustness.subsample_stability(onehot, model.stage2_model.labels_, n_rep)),
    ]
    summary = {"version": __version__, "n": int(len(X)), "stage1_k": model.stage1_k,
               "stage2_k": STAGE2_K,
               "stage2_silhouette_onehot": robustness.silhouette(onehot, arche),
               "archetype_sizes": {ARCHETYPE_NAMES[a]: int((arche == a).sum()) for a in range(STAGE2_K)}}

    if "school_id" in df.columns and df["school_id"].notna().all():
        first = ~df["school_id"].duplicated()
        sub, sfit = TypologyModel.fit(X[first.to_numpy()], stage1_k=model.stage1_k)
        summary["one_per_school"] = {
            "n": int(first.sum()),
            "silhouette": robustness.silhouette(sfit["onehot"], sfit["archetype"]),
            "ari_with_full_sample": float(ari(arche[first.to_numpy()], sfit["archetype"])),
            "sizes": np.bincount(sfit["archetype"]).tolist()}
        profile_table(sfit["scores"], sfit["archetype"]).round(3).to_csv(
            out / "sensitivity_one_per_school_profiles.csv")

    if legacy_scores:
        tab = pd.read_csv(legacy_scores) if str(legacy_scores).endswith(".csv") else pd.read_excel(legacy_scores)
        leg, sil = legacy_typology(tab)
        partitions["legacy_pca_group_scores"] = leg
        summary["legacy"] = {"silhouette_pc_space": sil, "sizes": np.bincount(leg).tolist(),
                             "ari_with_two_stage": float(ari(arche, leg))}
        pd.crosstab(pd.Series(leg, name="legacy"), pd.Series(arche, name="two_stage")).to_csv(
            out / "legacy_vs_two_stage_crosstab.csv")
        profile_table(scores, leg).round(3).to_csv(out / "tableS2_single_stage_profiles.csv")

    agree = robustness.agreement_matrix(partitions)
    agree.round(3).to_csv(out / "partition_agreement_ari.csv")
    pd.DataFrame(rows).round(3).to_csv(out / "table5_stability.csv", index=False)
    pd.Series({k: "/".join(map(str, np.bincount(v))) for k, v in partitions.items()},
              name="cluster_sizes").to_csv(out / "partition_sizes.csv")

    # Composite correlations (Table 3) and reliability (Table S1)
    composite_correlations(Z, scores).round(4).to_csv(out / "table3_composite_correlations.csv", index=False)
    reliability_table(Z).round(3).to_csv(out / "tableS1_reliability.csv", index=False)

    assign = pd.DataFrame({"archetype": arche})
    if "record_id" in df.columns:
        assign.insert(0, "record_id", df["record_id"].to_numpy())
    assign = pd.concat([assign, labels.reset_index(drop=True)], axis=1)
    assign.to_csv(out / "assignments.csv", index=False)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
