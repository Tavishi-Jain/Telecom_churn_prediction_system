# Archived project assets

The contents of this directory are retained for historical reference. They are
not imported by the active training script, FastAPI service, or Streamlit
client, and they do not feed the model served by the API.

- `notebooks/` contains the older exploratory notebook.
- `etl/` and `sql/` contain ETL and warehouse code for older data flows.
- `Dashboards/` and `CapturesGraphs/` contain disconnected dashboards and
  historical visual artifacts.

The active data flow reads `data/Telco_customer_churn.csv`,
`train_and_export_model.py` writes the model artifact and metadata, and
`app/main.py` loads that artifact for predictions. No production database or
dashboard integration is claimed.
