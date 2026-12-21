# Correspondence between outputs and the article

| article | output file (`--out` folder) |
|---|---|
| Table 3 – correlations with the composite and alternative criteria | `table3_composite_correlations.csv` |
| Table 4 – Stage-1 silhouette coefficients, k = 2–5 | `table4_stage1_silhouettes.csv` |
| Section 4.3 – selected Stage-1 solutions (k, sizes, cluster means) | `stage1_selected_solutions.csv` |
| Table 5 – robustness of the meta-clustering | `stage2_model_selection.csv`, `table5_stability.csv`, `partition_agreement_ari.csv`, `partition_sizes.csv`, `summary.json` |
| Table 6 – archetype profiles | `table6_archetype_profiles.csv` |
| Section 4.4 – between-archetype tests | `archetype_kruskal_wallis.csv` |
| Section 4.4 – one questionnaire per school | `sensitivity_one_per_school_profiles.csv`, `summary.json` |
| Section 4.4, Table S2 – convergence with the single-stage solution of the project report (requires `--legacy-group-scores`) | `legacy_vs_two_stage_crosstab.csv`, `tableS2_single_stage_profiles.csv`, `summary.json` |
| Table S1 – internal consistency | `tableS1_reliability.csv` |
| Archetype of each questionnaire | `assignments.csv` |
| Figures S1–S2 | `python scripts/make_supplementary_figures.py --indicators <file> --out <folder>` |
| Figure 1 – architecture of the pilot system | `docs/figures/architecture.tex` (TikZ; `pdflatex architecture.tex`) |
