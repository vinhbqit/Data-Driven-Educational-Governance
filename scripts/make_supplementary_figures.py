"""Supplementary Figures S1 and S2 of the article.

S1: two-dimensional PCA projections of the Stage-1 solutions for the six attribute
    groups discussed in Section 4.3 (G25, G24, G26, G30, G31, G09).
S2: radar chart of the three archetypes on key attribute groups.

Usage:
    python scripts/make_supplementary_figures.py --indicators data/synthetic/indicators_synthetic.csv --out outputs/figures
PCA is used only for display; clustering is done on the rescaled indicators.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ddeg.archetypes import ARCHETYPE_NAMES
from ddeg.config import GROUPS, INDICATORS
from ddeg.model import TypologyModel
from ddeg.preprocess import group_scores

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]   # Okabe-Ito
MARKERS = ["o", "s", "^", "D", "v"]
S1_GROUPS = [("G25", "Facilities"), ("G24", "Teacher sufficiency"), ("G26", "Equipment"),
             ("G30", "Professional development"), ("G31", "Supervision and adjustment"),
             ("G09", "Learning outcomes")]
S2_GROUPS = [("G05", "Student context\n(G05, rev.)"), ("G09", "Learning outcomes\n(G09)"),
             ("G24", "Teacher sufficiency\n(G24)"), ("G25", "Facilities\n(G25)"),
             ("G26", "Equipment\n(G26)"), ("G27", "School-plan\ndevelopment (G27)"),
             ("G29", "Plan\nimplementation (G29)"), ("G30", "Professional\ndevelopment (G30)")]
TIER = {2: ["low", "high"], 3: ["low", "intermediate", "high"],
        4: ["tier 1 (lowest)", "tier 2", "tier 3", "tier 4 (highest)"],
        5: ["tier 1 (lowest)", "tier 2", "tier 3", "tier 4", "tier 5 (highest)"]}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "legend.fontsize": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})


def figure_s1(model, fit, out: Path):
    Z, labels, grid = fit["Z"], fit["labels"], fit["grid"]
    gs = group_scores(Z)
    cols = {g.code: g.columns for g in GROUPS}
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 6.4))
    for ax, (code, name), letter in zip(axes.ravel(), S1_GROUPS, "abcdef"):
        X = Z[cols[code]].to_numpy(float)
        lab = labels[code].to_numpy()
        k = model.stage1_k[code]
        pca = PCA(n_components=2, random_state=0).fit(X)
        P = pca.transform(X)
        C = pca.transform(model.stage1_models[code].cluster_centers_)
        order = gs[code].groupby(lab).mean().sort_values().index.tolist()   # low -> high
        for rank, c in enumerate(order):
            m = lab == c
            ax.scatter(P[m, 0], P[m, 1], s=7, marker=MARKERS[rank], color=PALETTE[rank], alpha=0.55,
                       linewidths=0, label=f"{TIER[k][rank]}, n = {m.sum()}")
            ax.scatter(*C[c], s=60, marker="X", color=PALETTE[rank], edgecolor="black", linewidth=0.7, zorder=5)
        sil = grid.set_index("group").loc[code, f"k={k}"]
        ax.set_title(f"({letter}) {code} {name}\nk = {k}; silhouette = {sil:.3f}", loc="left")
        ev = pca.explained_variance_ratio_ * 100
        ax.set_xlabel(f"PC1 ({ev[0]:.0f}%)")
        ax.set_ylabel(f"PC2 ({ev[1]:.0f}%)")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1,
                  handletextpad=0.2, borderaxespad=0.0, markerscale=1.6, fontsize=6.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(w_pad=1.2, h_pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"FigureS1_stage1_pca.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def figure_s2(fit, out: Path):
    S, arche = fit["scores"], fit["archetype"]
    prof = S.groupby(arche).mean()
    n = np.bincount(arche)
    codes = [c for c, _ in S2_GROUPS]
    ang = np.linspace(0, 2 * np.pi, len(codes), endpoint=False).tolist()
    fig, ax = plt.subplots(figsize=(6.0, 5.6), subplot_kw={"polar": True})
    styles = ["-", "--", ":"]
    for a in range(3):
        v = prof.loc[a, codes].tolist()
        ax.plot(ang + ang[:1], v + v[:1], styles[a], color=PALETTE[a], linewidth=1.6,
                marker=MARKERS[a], markersize=3.5, label=f"Cluster {a}: {ARCHETYPE_NAMES[a]} (n = {n[a]})")
        ax.fill(ang + ang[:1], v + v[:1], color=PALETTE[a], alpha=0.06)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(ang)
    ax.set_xticklabels([l for _, l in S2_GROUPS])
    ax.tick_params(axis="x", pad=16, labelsize=7.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=6.5, color="0.35")
    ax.set_rlabel_position(22)
    ax.grid(color="0.8", linewidth=0.5)
    ax.spines["polar"].set_color("0.5")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncol=1)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"FigureS2_archetype_radar.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indicators", required=True)
    ap.add_argument("--out", default="outputs/figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X = pd.read_csv(a.indicators)[INDICATORS]
    model, fit = TypologyModel.fit(X)
    figure_s1(model, fit, out)
    figure_s2(fit, out)
    print("written:", *sorted(p.name for p in out.glob("FigureS*")))


if __name__ == "__main__":
    main()
