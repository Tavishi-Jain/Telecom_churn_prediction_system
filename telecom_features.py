"""Canonical feature definitions for the IBM Telco churn dataset."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd


TARGET_COLUMN = "Churn Value"

CATEGORICAL_FEATURES = [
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
]

NUMERIC_FEATURES = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

NO_PHONE_SERVICE = "No phone service"
NO_INTERNET_SERVICE = "No internet service"

ALLOWED_CATEGORIES = {
    "Gender": ("Female", "Male"),
    "Senior Citizen": ("No", "Yes"),
    "Partner": ("No", "Yes"),
    "Dependents": ("No", "Yes"),
    "Phone Service": ("No", "Yes"),
    "Multiple Lines": ("No", "Yes", NO_PHONE_SERVICE),
    "Internet Service": ("DSL", "Fiber optic", "No"),
    "Online Security": ("No", "Yes", NO_INTERNET_SERVICE),
    "Online Backup": ("No", "Yes", NO_INTERNET_SERVICE),
    "Device Protection": ("No", "Yes", NO_INTERNET_SERVICE),
    "Tech Support": ("No", "Yes", NO_INTERNET_SERVICE),
    "Streaming TV": ("No", "Yes", NO_INTERNET_SERVICE),
    "Streaming Movies": ("No", "Yes", NO_INTERNET_SERVICE),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "Paperless Billing": ("No", "Yes"),
    "Payment Method": (
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ),
}

SERVICE_ADDON_FEATURES = (
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
)

LEAKAGE_COLUMNS = [
    "Churn Label",
    "Churn Value",
    "Churn Score",
    "Churn Score Category",
    "CLTV",
    "CLTV Category",
    "Churn Category",
    "Churn Reason",
]


def validate_customer_feature_consistency(features: Mapping[str, object]) -> None:
    phone_service = features["Phone Service"]
    multiple_lines = features["Multiple Lines"]
    if (phone_service == "No") != (multiple_lines == NO_PHONE_SERVICE):
        raise ValueError(
            "Multiple Lines must be 'No phone service' exactly when Phone Service is 'No'"
        )

    has_no_internet = features["Internet Service"] == "No"
    for feature in SERVICE_ADDON_FEATURES:
        uses_no_internet = features[feature] == NO_INTERNET_SERVICE
        if has_no_internet != uses_no_internet:
            raise ValueError(
                f"{feature} must be 'No internet service' exactly when Internet Service is 'No'"
            )


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name="Telco_Churn")
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def validate_dataset(df: pd.DataFrame) -> None:
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset has no rows")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target contains missing values")
    if not set(df[TARGET_COLUMN].dropna().unique()).issubset({0, 1}):
        raise ValueError("Churn Value must contain only 0 and 1")
    for column, allowed in ALLOWED_CATEGORIES.items():
        invalid = sorted(set(df[column].dropna()) - set(allowed))
        if invalid:
            raise ValueError(f"{column} contains unsupported categories: {invalid}")
    if df["CustomerID"].duplicated().any():
        raise ValueError("CustomerID contains duplicate values")


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    validate_dataset(df)

    data = df.copy()
    data["Total Charges"] = pd.to_numeric(data["Total Charges"], errors="coerce")
    data["Tenure Months"] = pd.to_numeric(data["Tenure Months"], errors="coerce")
    data["Monthly Charges"] = pd.to_numeric(data["Monthly Charges"], errors="coerce")

    for column in NUMERIC_FEATURES:
        if (data[column] < 0).any():
            raise ValueError(f"{column} contains negative values")

    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMN].astype("int64").copy()
    return X, y
