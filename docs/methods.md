# Method specification

This document fixes every analytical decision implemented in `src/ddeg`, so that the analysis can be
re-run or audited without the original notebooks.

## 1. Input

A matrix of 492 school-level questionnaires × 198 coded indicators (`I001`–`I198`). The coding of
each indicator is given in `data/codebook.csv`:

| rule | coding |
|---|---|
| `area` | border/island = 1, mountainous/remote = 2, delta = 3, urban = 4 |
| `regional_policy` | Programme 135 = 1, border = 2, island = 3, none = 4 (nominal; see §6) |
| `national_standard` | not achieved = 1, level 1 = 2, level 2 = 3 |
| `accreditation` | not accredited = 1, levels 1–4 = 2–5 |
| `yes_no` | yes = 1, no = 0 |
| `subject_plan` | adapted mainly from textbook suggestions = 1, developed by the school = 2 |
| `reverse_percent` | 100 − reported percentage (ethnic-minority and poor/near-poor shares; share of pupils not completing the year) |
| `reverse_count` | 50 − reported head count (teachers whose highest qualification is a college or intermediate diploma) |
| `numeric` | value as reported (counts, percentages, ratios) |

The reflection constants reproduce the cleaned data set of the project; after min–max rescaling
they are immaterial, because c − x is mapped to 1 − x′.

## 2. Rescaling and group scores

Missing values are imputed with column means of the reference sample. Each indicator is rescaled by
(x − min)/(max − min); indicators whose observed range already lies within [0, 1] are left unchanged.
Clustering (Stage 1) always operates on these rescaled indicators.

For interpretation (archetype profiles, Kruskal–Wallis tests, composite criteria and the pilot
report) each group is summarised by one score in [0, 1] (`ddeg.scores.interpretive_scores`):

* by default, the unweighted mean of the group's rescaled indicators;
* G09 (learning outcomes): share of pupils rated excellent or good, (I012 + I013)/100;
* G10–G23 (staff), which the questionnaire records as head counts per category: a within-school
  composition index, so that the score describes the structure of the staff rather than the size
  of the school.

| group | composition index |
|---|---|
| G10 | managers with a master's or doctoral degree / all managers |
| G11 | permanently employed managers / all managers |
| G12 | managers rated good or excellent against the principal standards / rated managers |
| G13 | district- or provincial-level core managers / all managers (capped at 1) |
| G14 | mean of rescaled indicators (unchanged) |
| G15 | teachers with at least 10 years of service / all teachers |
| G16 | permanently employed teachers / all teachers |
| G17 | teachers with at least a bachelor's degree / all teachers |
| G18 | 1 − share of teachers trained outside a teaching field |
| G19 | teachers above the training standard / all teachers |
| G20 | teachers rated good or excellent against the professional standards / rated teachers |
| G21 | teachers in professional grades I or II / graded teachers |
| G22 | district- or provincial-level core teachers / all teachers (capped at 1) |
| G23 | percentage of teachers with school-level or higher awards / 100 |

Shares with a zero denominator are undefined and are replaced by the sample mean (for a new school,
by the mean stored in the fitted model). Profiles are reported on this scale without further
rescaling. The composite *Total* used in the article is, as in the project report, the unweighted
sum of the 198 rescaled indicators; because groups contribute in proportion to their number of
indicators, leave-one-out and equal-weight criteria are reported alongside it.

## 3. Stage 1

For each group g, K-Means with k-means++ initialisation, `n_init = 10`, `random_state = 42` and
`max_iter = 300` is fitted on the rescaled indicators of g for k ∈ {2, 3, 4, 5}. The silhouette
coefficient is computed in the same space. The chosen k maximises the silhouette (ties resolved
towards smaller k), with k = 3 retained for G24 (0.519 vs 0.498) and G26 (0.579 vs 0.575).
Principal component analysis is used only to draw two-dimensional plots.

## 4. Stage 2

Memberships are one-hot encoded with fixed categories 0,…,k_g − 1 (98 columns in total). K-Means
(`n_init = 10`, `random_state = 42`) is fitted for k = 2–6 and silhouettes are reported with Euclidean
and Hamming distances; k = 3 is used for interpretation. Archetypes are numbered by
`ddeg.archetypes`: 0 = lowest ethnic-minority-share score (least favourable context), 2 = lowest mean
of G24–G26 among the remaining clusters, 1 = the other cluster.

Comparison partitions: K-Means on integer-coded labels; K-Modes (Huang initialisation, 10 runs);
average-linkage agglomerative clustering on Hamming distances.

## 5. Diagnostics

* Relabelling invariance: Stage-1 codes are permuted at random within each group (100 times) and the
  integer-coded solution is re-estimated; agreement with the unpermuted solution is measured by ARI.
* Initialisation stability: 100 runs with `n_init = 1` and seeds 0–99.
* Subsample stability: 100 random 80 % subsamples; the refitted centroids assign all cases.
* Unit of analysis: the full two-stage procedure (with the k values of the main analysis) is
  re-estimated on the first questionnaire of each school.
* Kruskal–Wallis H with ε² = (H − k + 1)/(n − k) for differences between archetypes.

## 6. Sensitivity of the regional-policy indicator

`regional_policy` is nominal. Replacing its integer code with one-hot indicators in Stage 1 changes
the final typology only marginally (ARI ≥ 0.96 in the study data).

## 7. Exploratory single-stage solution

`ddeg.legacy` reproduces the solution first reported in the project report: group scores (31 groups
plus the composite total) are min–max rescaled, z-standardised and reduced to two principal
components, on which K-Means with k = 3 is fitted. It is used only to quantify convergence with the
two-stage typology.
