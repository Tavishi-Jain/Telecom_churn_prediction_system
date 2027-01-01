# Project Report

## Problem, users, and scope

Customer churn makes retention planning harder: teams need a way to prioritize
customers for review rather than treat every account identically. This
repository demonstrates binary classification using IBM's public Telco Customer
Churn sample. Its intended users are developers and analysts exploring a
reproducible modeling and serving workflow, not an operator's production
retention team.

The project goal is to train and serve a probability estimate for the sample's
`Churn Value` label, validate a fixed customer-feature contract, and expose
single-record and batch predictions through an API and a small interactive
client. The label records whether a customer left during the fiscal-quarter
snapshot represented in the source. It is not a forecast of a future period
and has no documented prediction horizon.

Out of scope are live-carrier performance claims, a 30-day forecast, customer
identity or role management, causal retention recommendations, campaign ROI,
and a verified production database or dashboard integration. The suggested
retention actions returned by the API are demo text, not evidence that an
intervention works.

## Architecture

The active path is CSV to a training script and serialized scikit-learn
pipeline, then FastAPI prediction endpoints. Streamlit calls the API when
available and can fall back to the local model. The legacy ETL, SQL,
dashboards, and notebook are archived and do not supply the active model.

```mermaid
flowchart LR
    CSV["IBM sample CSV"] --> Features["telecom_features.py"]
    Features --> Train["train_and_export_model.py"]
    Train --> Pipeline["app/telecom_churn_pipeline.joblib"]
    Train --> Metadata["model_metadata.json"]
    Pipeline --> API["FastAPI: /predict, /predict/raw, /predict/batch"]
    Metadata --> API
    UI["Streamlit form"] -->|"API key"| API
    UI -. "API unavailable" .-> Pipeline
```

`telecom_features.py` is the shared source for the feature order, allowed
categories, dataset validation, and service-consistency rules. The API's
Pydantic schema validates requests against that contract. Protected model and
prediction routes require the shared `X-API-Key`; root and health routes do
not.

## Data and preparation

The source is IBM's Telco Customer Churn base sample, present as a workbook
and CSV under `data/`. The repository tests assert that the CSV has 7,043
records and 33 columns: 5,174 retained and 1,869 churned. The direct binary
target is `Churn Value`. The model uses 19 input features (16 categorical, 3
numeric); identifiers and post-outcome or model-derived fields, including
`Churn Label`, `Churn Score`, `CLTV`, `Churn Category`, and `Churn Reason`,
are not model inputs.

Dataset preparation checks required columns, non-empty input, a non-missing
binary target, unique `CustomerID`, allowed categorical values, and
non-negative numeric measurements. Numeric fields are coerced to numeric;
invalid entries become missing values and are handled by the pipeline's
median imputer. The categorical pipeline uses most-frequent imputation and
one-hot encoding with unknown categories ignored at transform time. The
source notes do not establish exact observation dates or a forward-looking
label window. This public sample therefore cannot establish current
operator-specific performance or population representativeness. Confirm data
redistribution terms before commercial reuse; the repository's provenance
note does not treat the sample's terms as settled.

## Design decisions and trade-offs

- **A canonical 19-field contract:** training, API, and Streamlit share feature
  definitions and category/service consistency checks. This reduces schema
  drift and rejects impossible service combinations, at the cost of requiring
  callers to send the full sample schema.
- **A compact logistic-regression pipeline:** numeric median imputation and
  scaling are combined with categorical imputation and one-hot encoding.
  Training compares balanced and unweighted logistic regression with
  stratified five-fold cross-validation and selects by mean average precision.
  The checked-in metadata identifies the unweighted model. The active script
  does not compare other model families, so broader model superiority is not
  established.
- **A validation-selected operating threshold:** the script chooses the
  threshold that maximizes validation F1, then evaluates the frozen pipeline
  on the held-out test split. This makes the precision/recall balance
  reproducible but does not encode intervention costs or business utility.
- **An API plus lightweight client:** FastAPI supports single and batch
  records; Streamlit uses the API when healthy and can load the same local
  model when it is not. The fallback keeps the demonstration usable offline,
  but requires the local artifact and does not provide API-side controls.

## Testing and recorded results

From the repository root in PowerShell, the documented locked-environment
reproduction is:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\Activate.ps1
python -m pytest -q
docker compose -f app/docker-compose.yml config -q
```

Observed in this review: the locked Python 3.13 environment completed with
**17 passed** and one Starlette/AnyIO deprecation warning. Compose configuration
validation completed successfully. The suite exercises API-key behavior,
request validation, data shape and fingerprint, model feature ordering,
prediction compatibility, and selected held-out metrics.

The model metadata records a validation threshold of `0.385534` and held-out
metrics of ROC-AUC `0.848723`, PR-AUC `0.644961`, accuracy `0.779276`, churn
precision `0.570470`, churn recall `0.681818`, churn F1 `0.621194`, and Brier
score `0.135843`. The test suite reproduces and compares the first six listed
metrics; Brier score and the recorded confusion matrix are not asserted by
those tests. These are sample-only results, not production estimates.

A separate run of `python -m pytest -q` under the machine's default Python
3.14.5 and scikit-learn 1.9.0 produced 16 passed and one failed: the artifact
version assertion compares installed scikit-learn 1.9.0 with the model's
recorded 1.8.0. It also emitted estimator-unpickle version warnings. Using the
locked Python 3.13 / scikit-learn 1.8.0 environment passed.

## Limitations, failure cases, and next steps

- The sample is a fiscal-quarter snapshot without documented exact
  observation dates or a prediction horizon; its metrics do not establish
  forward prediction or deployment performance.
- The API uses one shared secret rather than per-user identity or roles.
  Protected endpoints return 503 when `API_KEY` is unset; startup fails if
  the model artifact is missing. `RATE_LIMIT` is configured in the API module
  but no rate-limiting middleware is wired into the request path.
- The training script updates metadata after combining training and
  validation rows for final fitting, then writes `len(X_train)` as
  `train_samples`. A fresh training run would therefore label the combined
  5,634-row fit set as the training split, while the checked-in metadata
  reports the initial 4,225-row training split.
- Docker configuration validation passed, but image build and container
  startup were not run in this review. PostgreSQL ETL loading and refresh of
  archived BI dashboards also remain unverified.

Next steps are to retain the original split count separately during training,
clarify whether rate limiting is intended, establish the supported runtime and
artifact-version policy, and validate the model and any retention experiment
on a current operator dataset with a defined outcome horizon. Treat the
archived ETL and dashboards as separate work until their data contracts and
runtime behavior are independently verified.
