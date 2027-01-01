"""Pydantic v2 models for the Telecom Churn Prediction API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from telecom_features import ALLOWED_CATEGORIES, validate_customer_feature_consistency


class CustomerInput(BaseModel):
    """Canonical 19-feature customer input."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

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
    tenure_months: int = Field(alias="Tenure Months", ge=0, strict=True)
    monthly_charges: float = Field(alias="Monthly Charges", ge=0, allow_inf_nan=False)
    total_charges: float = Field(alias="Total Charges", ge=0, allow_inf_nan=False)

    @field_validator("*", mode="before")
    @classmethod
    def validate_category(cls, value: Any, info: ValidationInfo) -> Any:
        feature = cls.model_fields[info.field_name].alias
        if feature not in ALLOWED_CATEGORIES:
            return value

        normalized = str(value).strip()
        if feature == "Gender":
            normalized = normalized.capitalize()
        if normalized not in ALLOWED_CATEGORIES[feature]:
            raise ValueError(f"Invalid {feature} value")
        return normalized

    @model_validator(mode="after")
    def validate_service_combinations(self) -> CustomerInput:
        validate_customer_feature_consistency(self.feature_row())
        return self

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
