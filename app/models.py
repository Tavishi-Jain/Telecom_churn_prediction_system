"""Pydantic v2 models for the Telecom Churn Prediction API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


YES_NO = {"Yes", "No"}

ALLOWED_SERVICES = {"Yes", "No", "No phone service", "No internet service"}


class CustomerInput(BaseModel):
    """Canonical 19-feature customer input."""

    model_config = ConfigDict(populate_by_name=True)

    gender: str = Field(alias="Gender")
    senior_citizen: str = Field(alias="Senior Citizen")
    partner: str = Field(alias="Partner")
    dependents: str = Field(alias="Dependents")
    phone_service: str = Field(alias="Phone Service")
    multiple_lines: str = Field(alias="Multiple Lines")
    internet_service: str = Field(alias="Internet Service")
    online_security: str = Field(alias="Online Security")
    online_backup: str = Field(alias="Online Backup")
    device_protection: str = Field(alias="Device Protection")
    tech_support: str = Field(alias="Tech Support")
    streaming_tv: str = Field(alias="Streaming TV")
    streaming_movies: str = Field(alias="Streaming Movies")
    contract: str = Field(alias="Contract")
    paperless_billing: str = Field(alias="Paperless Billing")
    payment_method: str = Field(alias="Payment Method")
    tenure_months: int = Field(alias="Tenure Months", ge=0)
    monthly_charges: float = Field(alias="Monthly Charges", ge=0)
    total_charges: float = Field(alias="Total Charges", ge=0)

    @field_validator(
        "senior_citizen",
        "partner",
        "dependents",
        "phone_service",
        "multiple_lines",
        "internet_service",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
        "contract",
        "paperless_billing",
        "payment_method",
        mode="before",
    )
    @classmethod
    def normalize_text(cls, value: Any) -> str:
        return str(value).strip()

    @field_validator("gender")
    @classmethod
    def normalize_gender(cls, value: Any) -> str:
        normalized = str(value).strip().capitalize()
        if normalized not in {"Male", "Female"}:
            raise ValueError("Gender must be Male or Female")
        return normalized

    @field_validator("senior_citizen", "partner", "dependents", "phone_service", "paperless_billing")
    @classmethod
    def validate_yes_no(cls, value: str) -> str:
        if value not in YES_NO:
            raise ValueError("Expected Yes or No")
        return value

    @field_validator("multiple_lines")
    @classmethod
    def validate_multiple_lines(cls, value: str) -> str:
        if value not in {"Yes", "No", "No phone service"}:
            raise ValueError("Invalid Multiple Lines value")
        return value

    @field_validator("internet_service")
    @classmethod
    def validate_internet_service(cls, value: str) -> str:
        if value not in {"DSL", "Fiber optic", "No"}:
            raise ValueError("Invalid Internet Service value")
        return value

    @field_validator(
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
    )
    @classmethod
    def validate_internet_addons(cls, value: str) -> str:
        if value not in ALLOWED_SERVICES:
            raise ValueError("Invalid internet-service option")
        return value

    @field_validator("contract")
    @classmethod
    def validate_contract(cls, value: str) -> str:
        if value not in {"Month-to-month", "One year", "Two year"}:
            raise ValueError("Invalid Contract value")
        return value

    @field_validator("payment_method")
    @classmethod
    def validate_payment(cls, value: str) -> str:
        allowed = {
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        }
        if value not in allowed:
            raise ValueError("Invalid Payment Method value")
        return value

    def feature_row(self) -> dict[str, Any]:
        return {
            "Gender": self.gender,
            "Senior Citizen": self.senior_citizen,
            "Partner": self.partner,
            "Dependents": self.dependents,
            "Phone Service": self.phone_service,
            "Multiple Lines": self.multiple_lines,
            "Internet Service": self.internet_service,
            "Online Security": self.online_security,
            "Online Backup": self.online_backup,
            "Device Protection": self.device_protection,
            "Tech Support": self.tech_support,
            "Streaming TV": self.streaming_tv,
            "Streaming Movies": self.streaming_movies,
            "Contract": self.contract,
            "Paperless Billing": self.paperless_billing,
            "Payment Method": self.payment_method,
            "Tenure Months": self.tenure_months,
            "Monthly Charges": self.monthly_charges,
            "Total Charges": self.total_charges,
        }


PredictRawInput = CustomerInput


class ChurnResponse(BaseModel):
    customer_index: int = 0
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: bool
    risk_level: str
    recommendation: str
    model_version: str
    threshold_used: float
    prediction_timestamp: str


class BatchInput(BaseModel):
    customers: list[CustomerInput] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    total_customers: int
    churners_predicted: int
    churn_rate_predicted: float
    predictions: list[ChurnResponse]
    model_version: str
    batch_timestamp: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float
    timestamp: str


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    framework: str
    optimal_threshold: float
    features: list[str]
    feature_importance: dict[str, float]
    dataset_info: dict[str, Any]
    test_metrics: dict[str, Any]
    description: str
