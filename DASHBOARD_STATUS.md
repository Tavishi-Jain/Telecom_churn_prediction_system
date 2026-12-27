# Dashboard Status

## Tableau

The existing `Telecom_churn_dashboard_tableau.twb` reads a text/CSV datasource named `telecom_churn_with_predictions.csv`.

Status:

- **Not PostgreSQL-connected**
- **Not verified against the IBM 33-column workbook**
- **Legacy dataset schema**
- **Excluded from the primary implementation claim**

It should not be presented as evidence that the IBM model or warehouse is operational.

## Power BI

The tracked PBIX is present, but no local Power BI Desktop or refresh engine is available in this environment.

Status:

- source connection not executed;
- refresh not verified;
- compatibility with the IBM sample not established;
- excluded from the current verified data-flow claim.

## Streamlit

`streamlit_app/app.py` now uses the canonical 19-field IBM schema.

Verified behavior:

- local model fallback uses `app/telecom_churn_pipeline.joblib`;
- API mode calls `POST /predict`;
- both paths use the same 19 feature names;
- no fake SHAP chart or hardcoded model leaderboard remains.

Environment-dependent behavior:

- interactive Streamlit rendering was not launched;
- live API mode was verified through direct HTTP smoke testing previously.
