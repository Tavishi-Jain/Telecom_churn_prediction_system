# Business Summary

## Scope

This project demonstrates churn classification on the public IBM Telco Customer Churn sample.

It does not demonstrate performance on a live operator's customers or a 30-day forecast horizon.

## Dataset

- 7,043 customers
- 26.537% churn label
- fiscal-quarter customer-status sample
- 19 model features

## Decision threshold

The test threshold was selected from validation data:

- threshold: 0.385534
- validation F1: 0.650062

At the held-out test set:

- recall: 68.18%
- precision: 57.05%
- F1: 62.12%

The threshold trades false alerts against missed churners. It is not a universal business threshold.

## Interpretation

The model can rank sample customers and support a retention prioritization experiment, but the sample lacks documented future observation horizons and may not represent current Indian telecom customers.

Campaign ROI should not be claimed until:

- actual customer eligibility and retention costs are known;
- a real outcome horizon is defined;
- an uplift or randomized experiment is available;
- calibration and performance are measured on that operator's production population.
