# Notebook Status

`notebooks/telecom_churn_analysis.ipynb` is historical exploratory work for an older synthetic 14-column dataset.

It must not be presented as evidence for the current IBM Telco model. It contains the obsolete:

- 243,553-row dataset assumption
- synthetic/unsupported churn metrics
- 0.871, 0.53 and 0.6799 claims
- legacy feature names

The maintained training implementation is `train_and_export_model.py` with reusable definitions in `telecom_features.py`.

Recommended future notebook form: a short audit/reproduction notebook that imports these modules and displays the final saved artifact metrics. A full duplicate of the training implementation should not be retained.
