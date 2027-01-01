# Telecom Churn Prediction

See the [project report](docs/PROJECT_REPORT.md) for scope, architecture,
data, design decisions, verification, limitations, and next steps.

## Problem

This project demonstrates binary churn classification on IBM's public Telco
Customer Churn sample. The served API uses the dataset's `Churn Value` label;
it does not predict a future period, represent a live carrier population, or
claim a 30-day horizon.

The API loads `app/telecom_churn_pipeline.joblib`. The checked-in model is an
unweighted scikit-learn `LogisticRegression` pipeline trained from
`data/Telco_customer_churn.csv`. The older ETL, SQL, dashboards, and notebook
are archived under `legacy/` and are not inputs to this model.

## Features

- FastAPI single-customer and batch prediction endpoints.
- API-key protection for model metadata and prediction endpoints.
- One canonical set of 19 model features, allowed categories, and
  service-consistency validation in `telecom_features.py`, shared by training,
  the API, and Streamlit.
- Streamlit single-customer form that calls the API or uses the local model
  when the API is offline.
- Git LFS model artifact, reproducible training script, pinned dependency
  lock, and test workflow on pushes and pull requests.

The canonical model fields are:

| Categorical | Numeric |
|---|---|
| Gender, Senior Citizen, Partner, Dependents, Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies, Contract, Paperless Billing, Payment Method | Tenure Months, Monthly Charges, Total Charges |

`/predict/raw` accepts the same feature contract as `/predict`; it does not
perform a separate feature-engineering step. The batch endpoint accepts up to
the limit defined by its request schema.

## Architecture

```mermaid
flowchart LR
    CSV["IBM Telco CSV"] --> Train["train_and_export_model.py"]
    Train --> Model["app/telecom_churn_pipeline.joblib"]
    Train --> Metadata["model_metadata.json"]
    Model --> API["FastAPI"]
    Metadata --> API
    UI["Streamlit"] -->|"X-API-Key"| API
    UI -->|"API offline"| Model
```

## Setup

Use Python **3.13** for the locked environment. From the repository root in
PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
git lfs pull
Copy-Item .env.example .env
```

Generate a private API key with
`python -c "import secrets; print(secrets.token_urlsafe())"` and put the
result in the root `.env` as `API_KEY=...`. Do not commit `.env`; `.env` is
ignored by Git. The API fails closed for protected routes until a key is
configured. `GET /` and `GET /health` remain available for service checks.

The model and workbook are tracked with Git LFS. A clean clone with LFS
retrieved the model artifact successfully; if the artifact is missing or is an
LFS pointer, run `git lfs pull` or rebuild it with the training command below.

## Usage

Start the API from the repository root:

```powershell
Set-Location app
python -m uvicorn main:app --reload --port 8000
```

The API documentation is at `http://localhost:8000/docs`. Send
`X-API-Key: <your API_KEY>` with requests to `GET /model/info`,
`POST /predict`, `POST /predict/raw`, and `POST /predict/batch`. Health checks
do not require the key.

Start the Streamlit client in another terminal:

```powershell
Set-Location streamlit_app
python -m streamlit run app.py
```

For Docker Compose, configure the root `.env` first, then run
`docker compose -f app/docker-compose.yml up --build`. The Compose
configuration validates, but the image build and container startup could not
be verified in this environment because the Docker engine was unavailable.

From the repository root, retrain the artifact and update its metadata from
the checked-in CSV:

```powershell
python train_and_export_model.py
```

## Tests

Install the exact dependency set with `python -m pip install -r
requirements.lock`, then run:

```powershell
python -m pytest -q
```

GitHub Actions uses the same lock file and runs the tests on every push and
pull request.

## Measured results

The model was retrained from the checked-in CSV using the locked environment
(Python 3.13.7 and scikit-learn 1.8.0). The run selected unweighted logistic
regression. The CSV contains 7,043 records: 5,174 retained and 1,869 churned.
It used stratified training, validation, and held-out test sets with 4,225,
1,409, and 1,409 rows, respectively. The threshold was selected on validation
data; the following values are from the held-out test set:

| Metric | Measured value |
|---|---:|
| ROC-AUC | 0.848723 |
| PR-AUC | 0.644961 |
| Accuracy | 0.779276 |
| Churn precision | 0.570470 |
| Churn recall | 0.681818 |
| Churn F1 | 0.621194 |
| Brier score | 0.135843 |

The validation-selected threshold is `0.385534`. These measurements describe
this public sample only; they are not production performance estimates.
`model_metadata.json` records the dataset fingerprint, model version, split
counts, threshold, and measured metrics.

## Limitations

- The sample describes churn during a fiscal-quarter snapshot; its exact
  observation dates and future prediction horizon are not documented.
- The sample may not represent a current operator's customer population.
- The API key is one shared secret, not per-user identity or role-based
  authorization; deploy behind HTTPS and manage the key outside source control.
- PostgreSQL/ETL integration and legacy dashboard refresh are not verified or
  claimed.
- Docker build and runtime remain unverified here because the Docker daemon was
  unavailable.
