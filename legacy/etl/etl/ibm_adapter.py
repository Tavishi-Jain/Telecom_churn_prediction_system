"""Safe normalization contract for the IBM Telco base-sample CSV."""

from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
    "Churn Value",
]


def normalize_ibm_csv(df: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS).difference(df.columns))
    if missing:
        raise ValueError(f"Missing required IBM columns: {missing}")

    result = df[REQUIRED_COLUMNS].copy()
    result["CustomerID"] = result["CustomerID"].astype("string").str.strip()
    if result["CustomerID"].duplicated().any():
        raise ValueError("Duplicate CustomerID values are not allowed")

    result["Churn Value"] = pd.to_numeric(
        result["Churn Value"], errors="coerce"
    )
    if result["Churn Value"].isna().any():
        raise ValueError("Churn Value contains missing values")
    if not set(result["Churn Value"].unique()).issubset({0, 1}):
        raise ValueError("Churn Value must contain only 0 and 1")

    for column in ["Tenure Months", "Monthly Charges", "Total Charges"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any():
            raise ValueError(f"{column} contains missing or invalid values")
        if (result[column] < 0).any():
            raise ValueError(f"{column} contains negative values")

    return result
