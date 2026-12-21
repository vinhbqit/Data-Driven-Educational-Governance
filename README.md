# Data-Driven Educational Governance

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25488529.svg)](https://doi.org/10.5281/zenodo.25488529)

Companion code for the article *"Data-Driven Educational Governance: A Two-Stage Machine Learning
Approach to Evaluating the Implementation of Vietnam's 2018 General Education Curriculum"*.

The repository implements the analysis reported in the article: 198 school-level indicators,
organised into 31 attribute groups that follow the CIPP (Context–Input–Process–Product) model, are
clustered within each group (Stage 1); the resulting group memberships are then clustered jointly to
obtain school archetypes (Stage 2). It also contains the diagnostics used to assess the typology and
the pilot web service that assigns a newly surveyed school to an archetype.

The survey data are confidential and are **not** included. A synthetic data set with the same
structure is provided so that every step can be run and tested.

## Contents

```
src/ddeg/            analysis package
  config.py          attribute groups, CIPP mapping, fixed settings (seeds, k grids)
  preprocess.py      mean imputation, min-max rescaling, group scores, composite total
  scores.py          interpretive group scores (staff composition indices, outcome share)
  stage1.py          K-Means within each attribute group; silhouette-based choice of k
  stage2.py          one-hot meta-clustering; integer-coded, K-Modes and hierarchical comparisons
  archetypes.py      reproducible numbering of the three archetypes
  robustness.py      relabelling invariance, initialisation and subsample stability, ARI
  composite.py       correlations with the composite total, leave-one-out and equal-weight criteria
  profiles.py        archetype profiles and Kruskal–Wallis tests
  reliability.py     Cronbach's alpha of multi-indicator groups
  legacy.py          exploratory single-stage solution of the project report (convergence check)
  model.py           fitted two-stage model used for prediction
  codebook.py        coding of LimeSurvey answers into the 198 indicators
  pipeline.py, cli.py
app/                 pilot Flask service and LimeSurvey end-page script
data/codebook.csv    the 198 indicators: group, LimeSurvey code, coding rule, item wording
data/synthetic/      synthetic indicator file (no survey values)
docs/                method specification and table-by-table reproduction guide
scripts/             helper scripts
tests/               automated tests (pytest)
```

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/vinhbqit/Data-Driven-Educational-Governance.git
cd Data-Driven-Educational-Governance
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"
pytest                                                  # six tests, about 5 s
```

## Quick start with synthetic data

```bash
ddeg synth --out data/synthetic/indicators_synthetic.csv
ddeg run --indicators data/synthetic/indicators_synthetic.csv \
         --out outputs/synthetic --model models/typology_model_synthetic.joblib
```

The synthetic file is generated from three latent profiles with arbitrary parameters; its results
illustrate the workflow and have no substantive meaning.

## Running the analysis on the study data

Place the cleaned indicator matrix in `data/raw/` (this folder is excluded from version control):

| column | content |
|---|---|
| `record_id` | questionnaire identifier (optional) |
| `school_id` | school identifier, used for the one-questionnaire-per-school sensitivity analysis (optional) |
| `I001` … `I198` | coded indicators, in the order and coding of `data/codebook.csv` |

```bash
ddeg run --indicators data/raw/indicators.csv \
         --legacy-group-scores data/raw/legacy_group_scores.csv \
         --out outputs/study --model models/typology_model.joblib
```

`--legacy-group-scores` is optional; it supplies the group-score table of the project report so that
the agreement between the exploratory single-stage solution and the two-stage typology can be
computed. `docs/reproducing_the_article.md` lists which output file corresponds to which table.

## Method in brief

1. **Coding and rescaling.** Ordered categories receive integer codes in substantive order, yes/no
   items are coded 1/0, and indicators with an unfavourable direction (shares of ethnic-minority and
   poor/near-poor students, share of pupils not completing the year, numbers of teachers below
   bachelor level) are reflected, so that higher values indicate a more favourable situation. Missing values are replaced
   by the sample mean and each indicator is min–max rescaled to [0, 1]; indicators already within
   [0, 1] are left unchanged.
2. **Stage 1.** For each of the 31 groups, K-Means (k-means++, 10 initialisations, seed 42) is fitted
   for k = 2–5; k is the silhouette maximiser, except for G24 and G26, where k = 3 is retained
   because it separates an intermediate tier while k = 2 is only marginally better.
3. **Stage 2.** The 31 nominal memberships are one-hot encoded (98 binary indicators) and clustered
   with K-Means (k = 3). Integer-coded labels, K-Modes and average-linkage clustering on Hamming
   distances are estimated for comparison only.
4. **Diagnostics.** Silhouette coefficients for k = 2–6, invariance to relabelling, stability across
   random initialisations and 80 % subsamples (Adjusted Rand Index), agreement between
   specifications, one questionnaire per school, and Kruskal–Wallis tests across archetypes.
5. **Composite associations.** Correlations of each group with the unweighted sum of all indicators
   are reported together with leave-one-out and equal-weight criteria and with student learning
   outcomes (G09), because the unweighted sum is dominated by the groups with most indicators.

Full details are given in `docs/methods.md`.

## Pilot self-assessment service

```bash
ddeg run --indicators data/raw/indicators.csv --out outputs/study --model models/typology_model.joblib
DDEG_MODEL=models/typology_model.joblib DDEG_ALLOWED_ORIGIN=https://your-limesurvey-host \
    flask --app app/app.py run --port 5050
```

`python scripts/make_limesurvey_js.py` regenerates `app/limesurvey/end_page.js` from the codebook.
After setting its `ENDPOINT`, paste the script into the end page of the questionnaire. The script
sends the raw answers; coding, rescaling and classification are performed by the service with the
statistics of the reference sample. New schools are assigned to the nearest Stage-1 centroid in each
group and then to the nearest Stage-2 centroid. Results are held in memory only. For production use,
serve the application behind HTTPS with a WSGI server (e.g. gunicorn) and restrict
`DDEG_ALLOWED_ORIGIN` to the survey host.

## Reproducibility

All stochastic steps use fixed seeds. With the study data, Stage-1 silhouette coefficients obtained
with scikit-learn 1.7.2 coincide with those of the original analysis (scikit-learn 1.6.1, Google
Colab) to four decimals for 30 of the 31 groups. Fitted models and outputs are not versioned; they are
regenerated by `ddeg run`.

## Data availability

The survey was completed by managers of primary schools under an agreement with the participating
provincial Departments of Education and Training. The de-identified indicator matrix is available
from the corresponding author on reasonable request. No school names, codes or personal data are
stored in this repository.

## Citation and licence

Please cite the article and this repository (`CITATION.cff`). Code is released under the MIT
licence. The work was supported by Hanoi National University of Education (project NV24-03).
