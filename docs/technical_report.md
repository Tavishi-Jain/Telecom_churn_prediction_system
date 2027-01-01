# Technical Report

## Dataset

The project uses the IBM Telco Customer Churn base sample:

- 7,043 rows
- 33 workbook columns
- direct binary target `Churn Value`
- 26.537% positive class
- source: IBM Cognos Analytics base-sample documentation

See `DATA_PROVENANCE.md`.

## Leakage exclusions

The following post-outcome or model-derived fields are excluded:

- Churn Label
- Churn Score
- Churn Score Category
- CLTV
- CLTV Category
- Churn Category
- Churn Reason

## Feature schema

The model uses 16 categorical and 3 numeric features. The authoritative implementation is `telecom_features.py`.

No synthetic engagement, salary, calls, SMS, data, or 30-day-churn features are invented.

## Split and training

- 60% training
- 20% validation
- 20% held-out test
- stratified split
- seed 42
- numeric median imputation plus StandardScaler
- categorical most-frequent imputation plus OneHotEncoder
- 5-fold training-only cross-validation
- validation-only threshold selection
- test metrics after final pipeline freeze

Only balanced and unweighted logistic regression were compared.

## Verified test metrics

- ROC-AUC: 0.848723
- PR-AUC: 0.644961
- Accuracy: 0.779276
- Precision: 0.570470
- Recall: 0.681818
- F1: 0.621194
- Brier score: 0.135843
- Validation-selected threshold: 0.385534

## Artifact

`app/telecom_churn_pipeline.joblib` is a serialized scikit-learn pipeline:

- one-hot preprocessing
- numeric scaling
- logistic regression

`model_metadata.json` records dataset hash, feature names, split counts, threshold and test metrics.

## Serving

FastAPI validates the 19 canonical fields, loads the pipeline and applies the
persisted threshold. `GET /model/info` and prediction endpoints require
`X-API-Key`; root and health checks remain public.

No Wald confidence intervals or SHAP claims are made.

## Known integration gaps

- The prior ETL, SQL, dashboards, and exploratory notebook are archived under `../legacy/`; they do not feed the served model.
- PostgreSQL loading and dashboard refresh are not verified or claimed.
- The archived notebook's historical metrics are not a benchmark for this model.
