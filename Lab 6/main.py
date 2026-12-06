# main.py -- Titanic Survival Predictor as a FastAPI service (Lab 6).
#
# Serves the SVC model trained in Lab 5 (four categorical features) plus
# the four fitted LabelEncoders. Artefacts are loaded ONCE at start-up
# (lifespan) and reused for every request; paths are relative to this
# file so the service runs from any working directory.
#
# Endpoints
#   GET  /health    readiness probe: {"status": "ok", ...}
#   GET  /metadata  allowed categories, read from the fitted encoders
#   POST /predict   survival prediction (200 / 400 / 422 / 500)
#   GET  /metrics   request counts and /predict latency (JSON)
#   GET  /version   model version + SHA-256 of the serving artefacts
#
# Error contract (Task 6.6)
#   422  malformed body: missing field or wrong type (Pydantic)
#   400  well-formed body, unknown category (LabelEncoder ValueError)
#   500  artefacts not loaded / unexpected server-side failure
#
# Run:  uvicorn main:app --host 0.0.0.0 --port 8000
# Docs: http://localhost:8000/docs

import hashlib
import logging
import pickle
import statistics
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas import PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

# Artefact files, in the order the model expects them as features.
ARTEFACTS = {
    "model": "svc_trained_model.pkl",
    "PClass": "pclass_encoder.pkl",
    "Gender": "gender_encoder.pkl",
    "Sibling": "sibling_encoder.pkl",
    "Embarked": "embarked_encoder.pkl",
}
# The target encoder is not needed to serve predictions, but Lab 5 saved
# it alongside the others; keep it in the inventory for completeness.
OPTIONAL_ARTEFACTS = {"Survived": "survived_encoder.pkl"}

FEATURE_ORDER = ["PClass", "Gender", "Sibling", "Embarked"]
MODEL_VERSION = "svc-1.0.0"

# ---------------------------------------------------------------------------
# Artefact loading (once, at start-up)
# ---------------------------------------------------------------------------
model = None
encoders: dict[str, object] = {}


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_artifacts() -> None:
    """Load the model and the four feature encoders into module globals."""
    global model
    missing = [name for name in ARTEFACTS.values() if not (BASE_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing artefact(s) in {BASE_DIR}: {missing}")
    model = _load_pickle(BASE_DIR / ARTEFACTS["model"])
    for field in FEATURE_ORDER:
        encoders[field] = _load_pickle(BASE_DIR / ARTEFACTS[field])
    logger.info(
        "Loaded %s (n_features_in=%s) and %d encoders",
        type(model).__name__,
        getattr(model, "n_features_in_", "?"),
        len(encoders),
    )


def artefact_sha256(name: str, length: int = 16) -> str:
    h = hashlib.sha256()
    with open(BASE_DIR / ARTEFACTS[name], "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:length]


# ---------------------------------------------------------------------------
# Request metrics (in-memory; enough for a lab service)
# ---------------------------------------------------------------------------
_metrics = {
    "requests_total": 0,
    "predict_total": 0,
    "responses_by_status": Counter(),
    "predict_latency_ms": deque(maxlen=200),  # last 200 /predict calls
}
_STARTED_AT = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    logger.info("Shutting down Titanic API")


app = FastAPI(
    title="Titanic Survival Predictor",
    description="Lab 6 — SVC model served with FastAPI (AI-101L, Dr. Muhammad Awais).",
    version=MODEL_VERSION,
    lifespan=lifespan,
)

# CORS -- the Next.js front end of Lab 12 calls this API from a browser.
# Tighten allow_origins before any real deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _record_metrics(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    _metrics["requests_total"] += 1
    _metrics["responses_by_status"][response.status_code] += 1
    if request.url.path == "/predict" and request.method == "POST":
        _metrics["predict_total"] += 1
        _metrics["predict_latency_ms"].append(round(elapsed_ms, 3))
    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Cheap readiness probe: 200 only when model + encoders are loaded."""
    ready = model is not None and len(encoders) == len(FEATURE_ORDER)
    return {
        "status": "ok" if ready else "not_ready",
        "model_loaded": model is not None,
        "encoders_loaded": len(encoders),
        "model_version": MODEL_VERSION,
    }


@app.get("/metadata")
def metadata():
    """Allowed categories per field, straight from the fitted encoders.

    Front ends should populate their dropdowns from here instead of
    hard-coding the lists: retraining with a new category then updates
    the UI automatically instead of breaking every request with a 400.
    """
    if not encoders:
        raise HTTPException(status_code=500, detail="Encoders not loaded")
    return {field: [str(v) for v in enc.classes_] for field, enc in encoders.items()}


@app.get("/version")
def version():
    """Model version and artefact checksums (proves WHICH artefacts serve)."""
    return {
        "model_version": MODEL_VERSION,
        "model_type": type(model).__name__ if model is not None else None,
        "feature_order": FEATURE_ORDER,
        "artifact_checksums": {
            name: artefact_sha256(name) for name in ARTEFACTS
        },
    }


@app.get("/metrics")
def metrics():
    """Request counts and /predict latency (JSON; no Prometheus dependency)."""
    latencies = list(_metrics["predict_latency_ms"])
    return {
        "uptime_seconds": round(time.time() - _STARTED_AT, 1),
        "requests_total": _metrics["requests_total"],
        "predict_total": _metrics["predict_total"],
        "responses_by_status": {
            str(k): v for k, v in sorted(_metrics["responses_by_status"].items())
        },
        "predict_latency_ms": {
            "count": len(latencies),
            "mean": round(statistics.mean(latencies), 3) if latencies else None,
            "p95": round(float(np.percentile(latencies, 95)), 3)
            if latencies
            else None,
            "max": max(latencies) if latencies else None,
        },
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict survival for one passenger.

    422 (Pydantic) for a missing field / wrong type; 400 when a category
    is well-formed but unknown to the encoders.
    """
    if model is None or not encoders:
        raise HTTPException(status_code=500, detail="Model artefacts not loaded")
    try:
        # Encode with the SAME encoders the model was trained on.
        encoded = {
            field: int(encoders[field].transform([getattr(req, field)])[0])
            for field in FEATURE_ORDER
        }
    except ValueError as exc:
        # Unknown category, e.g. PClass="Fourth".
        allowed = {f: [str(v) for v in encoders[f].classes_] for f in FEATURE_ORDER}
        raise HTTPException(
            status_code=400,
            detail={"error": str(exc), "allowed_values": allowed},
        )

    try:
        # A DataFrame carrying the feature names avoids sklearn's
        # "X does not have valid feature names" warning (the SVC was
        # fitted on a named DataFrame) and guarantees column order.
        frame = pd.DataFrame([encoded], columns=FEATURE_ORDER)
        label = int(np.ravel(model.predict(frame))[0])
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")

    # probability=False was set at training time, so this SVC has no
    # predict_proba. Report no confidence instead of a made-up constant.
    confidence = None
    if hasattr(model, "predict_proba"):
        try:
            confidence = float(model.predict_proba(frame)[0][label])
        except Exception:
            confidence = None

    return PredictResponse(
        predicted_label=label,
        prediction="SURVIVED" if label == 1 else "NOT SURVIVED",
        confidence=confidence,
        encoded_features=encoded,
    )


@app.get("/")
def root():
    return {
        "service": "Titanic Survival Predictor",
        "model_version": MODEL_VERSION,
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }
