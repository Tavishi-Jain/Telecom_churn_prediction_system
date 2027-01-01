"""
Production FastAPI service for Telecom Customer Churn Prediction.

Features
--------
- Lifespan context manager for model loading / teardown
- CORS middleware
- Custom request-logging middleware
- Pydantic v2 request/response validation
- Structured JSON logging
- Single and batch prediction endpoints
- Auto-computation of derived features from raw input
"""



import hmac
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from dotenv import load_dotenv

load_dotenv(PARENT_DIR / ".env")

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from logger import configure_logging
from models import (
    BatchInput,
    BatchResponse,
    ChurnResponse,
    CustomerInput,
    HealthResponse,
    ModelInfoResponse,
    PredictRawInput,
)
from telecom_features import FEATURE_COLUMNS

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

MODEL_PATH = BASE_DIR / "telecom_churn_pipeline.joblib"
METADATA_PATH = Path(os.getenv("METADATA_PATH", PARENT_DIR / "model_metadata.json"))
RATE_LIMIT = os.getenv("RATE_LIMIT", "100/minute")

# ──────────────────────────────────────────────────────────────────────────────
# Global state (populated during lifespan)
# ──────────────────────────────────────────────────────────────────────────────

_state: dict[str, Any] = {
    "pipeline": None,
    "metadata": {},
    "threshold": 0.28,
    "model_version": "unknown",
    "start_time": time.monotonic(),
}

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

logger = configure_logging("churn_api")

# ──────────────────────────────────────────────────────────────────────────────
# Lifespan
# ──────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, release resources on shutdown."""
    logger.info("Loading model …", extra={"model_path": str(MODEL_PATH)})

    if not MODEL_PATH.exists():
        logger.error("Model file not found", extra={"path": str(MODEL_PATH)})
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    _state["pipeline"] = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully")

    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _state["metadata"] = json.load(f)
        _state["threshold"] = float(_state["metadata"].get("optimal_threshold", 0.28))
        _state["model_version"] = _state["metadata"].get("model_version", "1.0.0")
        logger.info(
            "Metadata loaded",
            extra={
                "threshold": _state["threshold"],
                "version": _state["model_version"],
            },
        )
    else:
        logger.warning("model_metadata.json not found — using defaults")

    _state["start_time"] = time.monotonic()
    yield

    logger.info("Shutting down API — releasing resources")
    _state["pipeline"] = None

# ──────────────────────────────────────────────────────────────────────────────
# App
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Telecom Churn Prediction API",
    description=(
        "Demonstration REST API for the IBM Telco Customer Churn sample. "
        "Predictions are not claims about live subscribers or a 30-day horizon."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:8501").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────────────────────────────────────
# Request logging middleware
# ──────────────────────────────────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    logger.info(
        "HTTP request",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": elapsed_ms,
            "client_ip": request.client.host if request.client else "unknown",
        },
    )
    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    return response

# ──────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────────────────────────────────────

def _risk_level(prob: float) -> str:
    if prob < 0.25:
        return "LOW"
    elif prob < 0.45:
        return "MEDIUM"
    elif prob < 0.65:
        return "HIGH"
    return "CRITICAL"


def _recommendation(prob: float, risk: str) -> str:
    mapping = {
        "LOW": "No immediate action required. Monitor quarterly.",
        "MEDIUM": "Send a personalised retention offer and review plan suitability.",
        "HIGH": "Immediate outreach recommended; escalate to the retention team.",
        "CRITICAL": "Priority intervention: offer a loyalty discount or premium plan upgrade.",
    }
    return mapping[risk]


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    configured_key = os.getenv("API_KEY")
    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API key is not configured",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, configured_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def _customer_to_df(customer: CustomerInput) -> pd.DataFrame:
    return pd.DataFrame([customer.feature_row()], columns=FEATURE_COLUMNS)[FEATURE_COLUMNS]


def _predict_single(customer: CustomerInput, idx: int = 0) -> ChurnResponse:
    pipeline = _state["pipeline"]
    threshold = _state["threshold"]
    version = _state["model_version"]

    df = _customer_to_df(customer)
    prob = float(pipeline.predict_proba(df)[0, 1])
    churn = prob >= threshold
    risk = _risk_level(prob)

    return ChurnResponse(
        customer_index=idx,
        churn_probability=round(prob, 6),
        churn_prediction=churn,
        risk_level=risk,
        recommendation=_recommendation(prob, risk),
        model_version=version,
        threshold_used=threshold,
        prediction_timestamp=_now_iso(),
    )


def _compute_derived_features(raw: PredictRawInput) -> CustomerInput:
    """Raw and engineered endpoints now share the identical canonical input."""
    return raw

# ──────────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.get(
    "/",
    summary="API root",
    tags=["General"],
    response_model=dict,
)
async def root():
    """Welcome message and link to docs."""
    return {
        "service": "Telecom Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get(
    "/health",
    summary="Health check",
    tags=["General"],
    response_model=HealthResponse,
)
async def health(request: Request):
    """Liveness / readiness probe."""
    model_loaded = _state["pipeline"] is not None
    if not model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )
    return HealthResponse(
        status="healthy",
        model_loaded=model_loaded,
        model_version=_state["model_version"],
        uptime_seconds=round(time.monotonic() - _state["start_time"], 2),
        timestamp=_now_iso(),
    )


@app.get(
    "/model/info",
    summary="Model metadata",
    tags=["Model"],
    response_model=ModelInfoResponse,
    dependencies=[Depends(require_api_key)],
)
async def model_info(request: Request):
    """Return metadata about the loaded model."""
    meta = _state["metadata"]
    if not meta:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="model_metadata.json not available",
        )
    return ModelInfoResponse(
        model_name=meta.get("model_name", "Telco Churn Classifier"),
        model_version=meta.get("model_version", "unknown"),
        framework=meta.get("framework", "scikit-learn"),
        optimal_threshold=meta.get("optimal_threshold", 0.28),
        features=meta.get("features", FEATURE_COLUMNS),
        feature_importance=meta.get("feature_importance", {}),
        dataset_info=meta.get("dataset", {}),
        test_metrics=meta.get("test_metrics", {}),
        description=meta.get("description", ""),
    )


@app.post(
    "/predict",
    summary="Single customer churn prediction",
    tags=["Prediction"],
    response_model=ChurnResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
async def predict(request: Request, customer: CustomerInput):
    """
    Predict churn probability for a single customer.

    All 19 canonical IBM Telco features must be provided. `/predict/raw`
    accepts the same schema and does not perform a second interpretation.
    """
    if _state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not ready",
        )
    try:
        result = _predict_single(customer)
        logger.info(
            "Single prediction",
            extra={
                "prob": result.churn_probability,
                "risk": result.risk_level,
                "churn": result.churn_prediction,
            },
        )
        return result
    except Exception as exc:
        logger.exception("Prediction error", exc_info=exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        )


@app.post(
    "/predict/raw",
    summary="Predict from raw inputs (auto-compute derived features)",
    tags=["Prediction"],
    response_model=ChurnResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
async def predict_raw(request: Request, raw: PredictRawInput):
    """
    Accept the same canonical IBM Telco feature contract as `/predict`.
    """
    if _state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not ready",
        )
    try:
        customer = _compute_derived_features(raw)
        result = _predict_single(customer)
        logger.info(
            "Raw prediction",
            extra={"computed_tenure": customer.tenure_months, "prob": result.churn_probability},
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Raw prediction error", exc_info=exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        )


@app.post(
    "/predict/batch",
    summary="Batch churn prediction (up to 1 000 customers)",
    tags=["Prediction"],
    response_model=BatchResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
async def predict_batch(request: Request, batch: BatchInput):
    """
    Run predictions on up to 1 000 customers in a single call.
    Returns individual predictions plus aggregate statistics.
    """
    if _state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not ready",
        )
    try:
        pipeline = _state["pipeline"]
        threshold = _state["threshold"]
        version = _state["model_version"]

        rows = [c.feature_row() for c in batch.customers]
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)[FEATURE_COLUMNS]
        probs = pipeline.predict_proba(df)[:, 1]

        predictions: list[ChurnResponse] = []
        for idx, (prob, customer) in enumerate(zip(probs, batch.customers)):
            prob_f = float(prob)
            churn = prob_f >= threshold
            risk = _risk_level(prob_f)
            predictions.append(
                ChurnResponse(
                    customer_index=idx,
                    churn_probability=round(prob_f, 6),
                    churn_prediction=churn,
                    risk_level=risk,
                    recommendation=_recommendation(prob_f, risk),
                    model_version=version,
                    threshold_used=threshold,
                    prediction_timestamp=_now_iso(),
                )
            )

        churners = sum(1 for p in predictions if p.churn_prediction)
        total = len(predictions)

        logger.info(
            "Batch prediction complete",
            extra={
                "total": total,
                "churners": churners,
                "churn_rate": round(churners / total, 4),
            },
        )

        return BatchResponse(
            total_customers=total,
            churners_predicted=churners,
            churn_rate_predicted=round(churners / total, 4),
            predictions=predictions,
            model_version=version,
            batch_timestamp=_now_iso(),
        )
    except Exception as exc:
        logger.exception("Batch prediction error", exc_info=exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {exc}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Global exception handler
# ──────────────────────────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception", exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected error occurred. Please try again later."},
    )


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("RELOAD", "false").lower() == "true",
        workers=int(os.getenv("WORKERS", 1)),
        log_level="info",
    )
