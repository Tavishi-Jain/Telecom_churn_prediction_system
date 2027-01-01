"""Train and export the IBM Telco churn model with a held-out test set."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn import __version__ as sklearn_version
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telecom_features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    load_dataset,
    prepare_features,
)


SEED = 42
DATA_PATH = Path("data/Telco_customer_churn.csv")
MODEL_PATH = Path("app/telecom_churn_pipeline.joblib")
METADATA_PATH = Path("model_metadata.json")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_threshold(y_true: pd.Series, probabilities: pd.Series | list[float] | object) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    candidates: list[tuple[float, float]] = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        candidates.append((f1_score(y_true, predictions), float(threshold)))
    return max(candidates, key=lambda item: item[0])


def main() -> None:
    df = load_dataset(DATA_PATH)
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=SEED,
        stratify=y_train,
    )

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])

    candidates = [
        (
            "logistic_regression",
            Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=SEED,
                )),
            ]),
        ),
        (
            "logistic_regression_unweighted",
            Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(
                    max_iter=2000,
                    random_state=SEED,
                )),
            ]),
        ),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    selection = {}
    for name, candidate in candidates:
        scores = cross_validate(
            candidate,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "average_precision": "average_precision",
                "f1": "f1",
            },
            n_jobs=-1,
        )
        selection[name] = {
            "roc_auc": {
                "mean": round(float(scores["test_roc_auc"].mean()), 6),
                "std": round(float(scores["test_roc_auc"].std()), 6),
            },
            "average_precision": {
                "mean": round(float(scores["test_average_precision"].mean()), 6),
                "std": round(float(scores["test_average_precision"].std()), 6),
            },
            "f1": {
                "mean": round(float(scores["test_f1"].mean()), 6),
                "std": round(float(scores["test_f1"].std()), 6),
            },
        }

    best_name = max(
        candidates,
        key=lambda item: selection[item[0]]["average_precision"]["mean"],
    )[0]
    best_pipeline = dict(candidates)[best_name]

    best_pipeline.fit(X_train, y_train)
    validation_probabilities = best_pipeline.predict_proba(X_validation)[:, 1]
    validation_f1, optimal_threshold = choose_threshold(
        y_validation,
        validation_probabilities,
    )

    best_pipeline.fit(
        pd.concat([X_train, X_validation], axis=0),
        pd.concat([y_train, y_validation], axis=0),
    )
    test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= optimal_threshold).astype(int)

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, test_predictions)), 6),
        "precision_churn": round(float(precision_score(y_test, test_predictions, pos_label=1, zero_division=0)), 6),
        "recall_churn": round(float(recall_score(y_test, test_predictions, pos_label=1, zero_division=0)), 6),
        "f1_score_churn": round(float(f1_score(y_test, test_predictions, pos_label=1, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, test_probabilities)), 6),
        "pr_auc": round(float(average_precision_score(y_test, test_probabilities)), 6),
        "brier_score": round(float(brier_score_loss(y_test, test_probabilities)), 6),
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": confusion_matrix(y_test, test_predictions, labels=[0, 1]).tolist(),
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "model_name": "IBM Telco Logistic Churn Classifier",
        "model_version": "2.0.0",
        "model_file": str(MODEL_PATH).replace("\\", "/"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "framework": "scikit-learn",
        "scikit_learn_version": sklearn_version,
        "python_version": platform.python_version(),
        "selected_model": best_name,
        "model_selection": selection,
        "optimal_threshold": round(optimal_threshold, 6),
        "threshold_metric": "maximum validation F1",
        "validation_f1": round(validation_f1, 6),
        "dataset": {
            "source": "IBM Telco Customer Churn base sample",
            "path": str(DATA_PATH).replace("\\", "/"),
            "sha256": file_sha256(DATA_PATH),
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "validation_samples": int(len(X_validation)),
            "test_samples": int(len(X_test)),
            "churn_rate": round(float(y.mean()), 6),
            "retained_count": int((y == 0).sum()),
            "churned_count": int((y == 1).sum()),
        },
        "target": {
            "column": TARGET_COLUMN,
            "positive_class": 1,
            "definition": "Customer left the company during the fiscal quarter represented by the IBM sample.",
        },
        "features": CATEGORICAL_FEATURES + NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "excluded_leakage_columns": [
            "Churn Label",
            "Churn Score",
            "Churn Score Category",
            "CLTV",
            "CLTV Category",
            "Churn Category",
            "Churn Reason",
        ],
        "test_metrics": test_metrics,
        "limitations": [
            "The sample is a cross-sectional/quarter snapshot; exact observation and forecast horizons are not documented.",
            "The dataset may not represent a current or real-world live operator population.",
            "Test metrics describe this public sample only.",
            "No claim of 30-day prediction is made.",
        ],
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
