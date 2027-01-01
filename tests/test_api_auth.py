import sys
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from main import app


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


def test_prediction_and_model_info_require_a_configured_matching_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=VALID_CUSTOMER).status_code == 503

        monkeypatch.setenv("API_KEY", "test-api-key")
        assert client.post("/predict", json=VALID_CUSTOMER).status_code == 401
        assert client.get("/model/info").status_code == 401
        assert client.post(
            "/predict",
            json=VALID_CUSTOMER,
            headers={"X-API-Key": "wrong-key"},
        ).status_code == 401
        response = client.post(
            "/predict",
            json=VALID_CUSTOMER,
            headers={"X-API-Key": "test-api-key"},
        )
        assert response.status_code == 200
        assert 0 <= response.json()["churn_probability"] <= 1
