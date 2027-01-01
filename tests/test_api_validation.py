import pytest
from pydantic import ValidationError


from app.models import CustomerInput
from telecom_features import ALLOWED_CATEGORIES, CATEGORICAL_FEATURES, FEATURE_COLUMNS


VALID_CUSTOMER = {
    "Gender": "Female",
    "Senior Citizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "DSL",
    "Online Security": "No",
    "Online Backup": "Yes",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "No",
    "Streaming Movies": "Yes",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Tenure Months": 12,
    "Monthly Charges": 70.0,
    "Total Charges": 840.0,
}


def test_api_schema_uses_canonical_feature_and_category_definitions():
    aliases = [field.alias for field in CustomerInput.model_fields.values()]

    assert aliases == FEATURE_COLUMNS
    assert set(ALLOWED_CATEGORIES) == set(CATEGORICAL_FEATURES)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"Phone Service": "No", "Multiple Lines": "Yes"},
            "Multiple Lines",
        ),
        (
            {"Phone Service": "Yes", "Multiple Lines": "No phone service"},
            "Multiple Lines",
        ),
        (
            {"Internet Service": "No", "Online Security": "Yes"},
            "Online Security",
        ),
        (
            {"Internet Service": "DSL", "Tech Support": "No internet service"},
            "Tech Support",
        ),
    ],
)
def test_api_rejects_impossible_service_combinations(changes, message):
    with pytest.raises(ValidationError, match=message):
        CustomerInput(**(VALID_CUSTOMER | changes))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Monthly Charges", float("inf")),
        ("Total Charges", float("nan")),
        ("Tenure Months", True),
    ],
)
def test_api_rejects_non_finite_or_non_integer_numeric_values(field, value):
    with pytest.raises(ValidationError):
        CustomerInput(**(VALID_CUSTOMER | {field: value}))


def test_api_rejects_unrecognized_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CustomerInput(**(VALID_CUSTOMER | {"Churn Value": 1}))
