"""Streamlit client for the IBM Telco churn FastAPI model."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = ROOT_DIR / "app"
for import_path in (ROOT_DIR, APP_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

load_dotenv(ROOT_DIR / ".env")

from models import CustomerInput
from telecom_features import (
    ALLOWED_CATEGORIES,
    FEATURE_COLUMNS,
    NO_INTERNET_SERVICE,
    NO_PHONE_SERVICE,
)

API_URL = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")
FEATURES = FEATURE_COLUMNS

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
    gender = st.selectbox("Gender", ALLOWED_CATEGORIES["Gender"])
    senior = st.selectbox("Senior Citizen", ALLOWED_CATEGORIES["Senior Citizen"])
    partner = st.selectbox("Partner", ALLOWED_CATEGORIES["Partner"])
    dependents = st.selectbox("Dependents", ALLOWED_CATEGORIES["Dependents"])
    phone = st.selectbox("Phone Service", ALLOWED_CATEGORIES["Phone Service"])
    multiple_options = [
        value
        for value in ALLOWED_CATEGORIES["Multiple Lines"]
        if (value == NO_PHONE_SERVICE) == (phone == "No")
    ]
    multiple = st.selectbox("Multiple Lines", multiple_options)
    internet = st.selectbox("Internet Service", ALLOWED_CATEGORIES["Internet Service"])
    contract = st.selectbox("Contract", ALLOWED_CATEGORIES["Contract"])
with col2:
    addon_options = [
        value
        for value in ALLOWED_CATEGORIES["Online Security"]
        if (value == NO_INTERNET_SERVICE) == (internet == "No")
    ]
    security = st.selectbox("Online Security", addon_options)
    backup = st.selectbox("Online Backup", addon_options)
    protection = st.selectbox("Device Protection", addon_options)
    support = st.selectbox("Tech Support", addon_options)
    tv = st.selectbox("Streaming TV", addon_options)
    movies = st.selectbox("Streaming Movies", addon_options)
    paperless = st.selectbox("Paperless Billing", ALLOWED_CATEGORIES["Paperless Billing"])
    payment = st.selectbox("Payment Method", ALLOWED_CATEGORIES["Payment Method"])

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
    try:
        features = CustomerInput(**features).feature_row()
    except ValidationError as exc:
        st.error(f"Invalid customer input: {exc}")
        st.stop()

    if api_online:
        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=features,
                headers={"X-API-Key": API_KEY},
                timeout=10,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            st.error(f"API request failed: {exc}")
            st.stop()
    else:
        model_path = APP_DIR / "telecom_churn_pipeline.joblib"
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
