"""Streamlit client for the IBM Telco churn FastAPI model."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")

FEATURES = [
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
]

YES_NO = ["Yes", "No"]
PHONE_LINES = ["No", "Yes"]
INTERNET = ["No", "DSL", "Fiber optic"]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]

st.set_page_config(page_title="Telco Churn Demo", layout="wide")
st.title("Telco Customer Churn — Verified Demo")
st.caption(
    "Demo prediction based on the IBM Telco Customer Churn sample. "
    "This is not a 30-day real-customer prediction."
)

try:
    health = requests.get(f"{API_URL}/health", timeout=2)
    api_online = health.status_code == 200
except requests.RequestException:
    api_online = False

with st.sidebar:
    st.subheader("Prediction source")
    st.write("API online" if api_online else "API offline")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", YES_NO)
    partner = st.selectbox("Partner", YES_NO)
    dependents = st.selectbox("Dependents", YES_NO)
    phone = st.selectbox("Phone Service", YES_NO)
    multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", INTERNET)
    contract = st.selectbox("Contract", CONTRACTS)
with col2:
    security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    paperless = st.selectbox("Paperless Billing", YES_NO)
    payment = st.selectbox("Payment Method", PAYMENTS)

col3, col4, col5 = st.columns(3)
with col3:
    tenure = st.number_input("Tenure Months", min_value=0, max_value=120, value=12)
with col4:
    monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
with col5:
    total = st.number_input("Total Charges", min_value=0.0, value=840.0)

features = {
    "Gender": gender,
    "Senior Citizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "Phone Service": phone,
    "Multiple Lines": multiple,
    "Internet Service": internet,
    "Online Security": security,
    "Online Backup": backup,
    "Device Protection": protection,
    "Tech Support": support,
    "Streaming TV": tv,
    "Streaming Movies": movies,
    "Contract": contract,
    "Paperless Billing": paperless,
    "Payment Method": payment,
    "Tenure Months": tenure,
    "Monthly Charges": monthly,
    "Total Charges": total,
}

if st.button("Predict"):
    if api_online:
        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=features,
                timeout=10,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            st.error(f"API request failed: {exc}")
            st.stop()
    else:
        model_path = Path(__file__).resolve().parent.parent / "app" / "telecom_churn_pipeline.joblib"
        if not model_path.exists():
            st.error("Local model artifact is missing.")
            st.stop()
        pipeline = joblib.load(model_path)
        frame = pd.DataFrame([features], columns=FEATURES)
        probability = float(pipeline.predict_proba(frame)[0, 1])
        metadata_path = model_path.parent.parent / "model_metadata.json"
        threshold = 0.5
        if metadata_path.exists():
            threshold = float(json.loads(metadata_path.read_text()).get("optimal_threshold", 0.5))
        result = {
            "churn_probability": probability,
            "churn_prediction": probability >= threshold,
            "risk_level": "LOW" if probability < 0.25 else "MEDIUM" if probability < 0.45 else "HIGH" if probability < 0.65 else "CRITICAL",
            "threshold_used": threshold,
        }

    st.metric("Churn probability", f"{result['churn_probability']:.3%}")
    st.metric("Predicted class", "Churn" if result["churn_prediction"] else "Retain")
    st.write(f"Risk: **{result['risk_level']}**")
