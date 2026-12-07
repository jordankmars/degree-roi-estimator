# Program-Level Debt-to-Earnings Risk (MIS 545)

This project estimates which postsecondary programs (institution × field of study × credential level) leave
graduates with median federal loan debt that is high relative to their first-year earnings, and it examines which
program and institutional characteristics are associated with that risk. All data come from the U.S. Department of
Education's College Scorecard.

## Problem definition

A program is classified as **high risk** when the annual payment on its median debt, amortized over 10 years at 6%
interest, exceeds 8% of its median first-year earnings. This condition is equivalent to a debt-to-earnings ratio
above 0.60. The models predict this classification and the log debt-to-earnings ratio. A program's own debt and
earnings are used only to construct these targets and are excluded from the model inputs.

## Excluded variables

The models do not use the racial or gender composition of an institution's students. The unit of analysis is the
academic program, and the objective is to estimate how a program's structure (field, credential level, cost and
institutional setting) relates to graduates' debt and earnings. Median earnings partly reflect labor-market
disparities by race and gender that originate outside the program. Including composition variables would allow the
model to attribute those disparities to the program, so that otherwise comparable programs could receive different
estimates solely because of the demographic profile of their students. Because the estimates are intended to
characterize programs rather than individual applicants or student populations, these variables are excluded.

Two institutional designations are retained: historically Black college or university (HBCU) status and women-only
status. They are fixed classifications of institutional mission rather than measures of enrollment composition, and
together they account for less than 0.3% of the mean absolute SHAP attribution in each model
(`demographic_flag_shap_share` in `outputs/metrics.json`). Socioeconomic indicators (Pell grant share, first-generation share and median family
income) are retained as measures of institutional context.

## Repository structure

```
src/features.py         data loading, out-of-fold peer benchmarks and the feature matrix
src/train.py            tuning, evaluation on held-out institutions, ablations, SHAP and application artifacts
src/figures.py          evaluation figures, generated from saved training outputs
app/app.py              Streamlit application (Program Debt Risk Explorer)
data/raw/               College Scorecard Institution file (Most Recent Cohorts, November 2, 2026 release)
data/processed/         programs.parquet: every program with reported values and model estimates
models/                 bundle.joblib: fitted models
outputs/                metrics.json, test_predictions.parquet and figures
```

The Field of Study file (`Most-Recent-Cohorts-Field-of-Study.csv`, approximately 200 MB) exceeds GitHub's file size
limit and is not included. It is available from https://collegescorecard.ed.gov/data. By default `src/train.py`
reads it from the parent directory; the `--fos` argument specifies another location.

## Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/train.py          # approximately 12 minutes on a laptop; also generates the figures
.venv/bin/streamlit run app/app.py     # serves the application at http://localhost:8501
```

`train.py --n-iter 4` performs a shorter hyperparameter search for testing purposes.

## Deployment

The application is deployed at https://degree-roi-estimator.streamlit.app.

The application can be deployed on Streamlit Community Cloud with main file path `app/app.py` and Python 3.13. It
reads only `data/processed/programs.parquet`, `models/bundle.joblib` and `outputs/`, all of which are included in the
repository. Package versions in `requirements.txt` are pinned because the serialized models require the version of
scikit-learn with which they were trained; the models must be retrained after any upgrade.
