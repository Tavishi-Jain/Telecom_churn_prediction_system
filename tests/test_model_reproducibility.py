import json
import unittest
from pathlib import Path
import sys

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from telecom_features import FEATURE_COLUMNS, load_dataset, prepare_features


ROOT = Path(__file__).resolve().parents[1]


class ModelReproducibilityTests(unittest.TestCase):
    def test_dataset_shape_target_and_fingerprint(self):
        df = load_dataset(ROOT / "data" / "Telco_customer_churn.csv")
        X, y = prepare_features(df)

        self.assertEqual(df.shape, (7043, 33))
        self.assertEqual(X.shape, (7043, 19))
        self.assertEqual(y.value_counts().to_dict(), {0: 5174, 1: 1869})

        metadata = json.loads(
            (ROOT / "model_metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            metadata["dataset"]["sha256"],
            "b21802f51fac022c7b215fd632dbb415e0402d0b4e67ff6a93c8612f4cf01380",
        )

    def test_feature_order_matches_model_metadata(self):
        metadata = json.loads(
            (ROOT / "model_metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata["features"], FEATURE_COLUMNS)

    def test_serialized_pipeline_predictions_match_metadata_threshold(self):
        df = load_dataset(ROOT / "data" / "Telco_customer_churn.csv")
        X, _ = prepare_features(df)
        pipeline = joblib.load(ROOT / "app" / "telecom_churn_pipeline.joblib")
        metadata = json.loads(
            (ROOT / "model_metadata.json").read_text(encoding="utf-8")
        )

        self.assertEqual(metadata["scikit_learn_version"], sklearn.__version__)
        probabilities = pipeline.predict_proba(X.iloc[:20])[:, 1]
        predictions = pipeline.predict(X.iloc[:20])

        self.assertEqual(len(probabilities), 20)
        self.assertEqual(len(predictions), 20)
        self.assertTrue(
            all(0.0 <= float(probability) <= 1.0 for probability in probabilities)
        )
        self.assertTrue(set(predictions).issubset({0, 1}))
        self.assertGreater(metadata["optimal_threshold"], 0.0)
        self.assertLess(metadata["optimal_threshold"], 1.0)

    def test_saved_artifact_reproduces_reported_heldout_metrics(self):
        df = load_dataset(ROOT / "data" / "Telco_customer_churn.csv")
        X, y = prepare_features(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_train,
            y_train,
            test_size=0.25,
            random_state=42,
            stratify=y_train,
        )
        pipeline = joblib.load(ROOT / "app" / "telecom_churn_pipeline.joblib")
        metadata = json.loads(
            (ROOT / "model_metadata.json").read_text(encoding="utf-8")
        )

        validation_probabilities = pipeline.predict_proba(X_validation)[:, 1]
        threshold = float(metadata["optimal_threshold"])
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]
        test_predictions = (test_probabilities >= threshold).astype(int)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, test_predictions)), 6),
            "precision_churn": round(float(precision_score(y_test, test_predictions, pos_label=1, zero_division=0)), 6),
            "recall_churn": round(float(recall_score(y_test, test_predictions, pos_label=1, zero_division=0)), 6),
            "f1_score_churn": round(float(f1_score(y_test, test_predictions, pos_label=1, zero_division=0)), 6),
            "roc_auc": round(float(roc_auc_score(y_test, test_probabilities)), 6),
            "pr_auc": round(float(average_precision_score(y_test, test_probabilities)), 6),
        }
        reported = metadata["test_metrics"]
        for key, value in metrics.items():
            self.assertEqual(value, reported[key])

    def test_api_feature_row_matches_direct_artifact_input(self):
        sys.path.insert(0, str(ROOT / "app"))
        from models import CustomerInput

        payload = {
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
        customer = CustomerInput(**payload)
        pipeline = joblib.load(ROOT / "app" / "telecom_churn_pipeline.joblib")

        api_frame = pd.DataFrame([customer.feature_row()], columns=FEATURE_COLUMNS)
        direct_frame = pd.DataFrame([payload], columns=FEATURE_COLUMNS)

        api_probability = float(pipeline.predict_proba(api_frame)[0, 1])
        direct_probability = float(pipeline.predict_proba(direct_frame)[0, 1])
        self.assertEqual(api_probability, direct_probability)

    def test_api_rejects_invalid_categorical_and_negative_numeric_values(self):
        sys.path.insert(0, str(ROOT / "app"))
        from models import CustomerInput
        from pydantic import ValidationError

        payload = {
            "Gender": "Unknown",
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
            "Tenure Months": -1,
            "Monthly Charges": 70.0,
            "Total Charges": 840.0,
        }
        with self.assertRaises(ValidationError):
            CustomerInput(**payload)

    def test_ibm_etl_adapter_rejects_duplicates_and_invalid_target(self):
        sys.path.insert(0, str(ROOT / "legacy" / "etl"))
        from etl.ibm_adapter import normalize_ibm_csv

        df = load_dataset(ROOT / "data" / "Telco_customer_churn.csv").iloc[:20].copy()
        normalized = normalize_ibm_csv(df)
        self.assertEqual(normalized.shape, (20, 21))

        duplicate = pd.concat([df.iloc[:1], df.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            normalize_ibm_csv(duplicate)

        invalid = df.iloc[:1].copy()
        invalid["Churn Value"] = 2
        with self.assertRaises(ValueError):
            normalize_ibm_csv(invalid)


if __name__ == "__main__":
    unittest.main()
