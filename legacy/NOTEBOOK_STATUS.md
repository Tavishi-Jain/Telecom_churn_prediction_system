# Notebook Status

`notebooks/telecom_churn_analysis.ipynb` is historical exploratory work for an older synthetic dataset.

It must not be presented as evidence for the current IBM Telco model. It contains unsupported historical dataset-size, feature, and metric claims:

- synthetic churn metrics
- legacy feature names

The maintained training implementation is `train_and_export_model.py` with reusable definitions in `telecom_features.py`.

Recommended future notebook form: a short audit/reproduction notebook that imports these modules and displays the final saved artifact metrics. A full duplicate of the training implementation should not be retained.
