"""SafeMotion Edge — FastAPI inference server.

Exposes three main endpoints:
  POST /predict     — run model inference on a single IMU window
  GET  /health      — liveness + readiness probe
  GET  /stats/{id}  — per-worker risk statistics

Design decisions:
- Application-startup model loading (single load, many requests).
- Global RiskScorer and AlertEngine instances (stateful streaming).
- Structured logging with request IDs for traceability.
- Async endpoint handlers for non-blocking I/O.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from safemotion.api.schemas import (
    BenchmarkResponse,
    HealthResponse,
    InferenceResponse,
    WindowPayload,
)
from safemotion.inference.runtime import EdgeRuntime
from safemotion.monitoring.alert_engine import AlertEngine
from safemotion.monitoring.risk_scorer import RiskScorer
from safemotion.utils.config import load_config
from safemotion.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# ── Application state ──────────────────────────────────────────────────────
_runtime: EdgeRuntime | None = None
_scorer: RiskScorer | None = None
_alert_engine: AlertEngine | None = None
_cfg: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and initialise global components on startup."""
    global _runtime, _scorer, _alert_engine, _cfg

    setup_logging(level=logging.INFO, log_file="logs/api.log")
    _cfg = load_config()

    model_path = Path(_cfg["api"]["model_path"])
    if model_path.exists():
        _runtime = EdgeRuntime(model_path)
    else:
        logger.warning(
            "Model not found at %s — /predict will be unavailable until trained.",
            model_path,
        )

    alert_cfg = _cfg.get("alerting", {})
    _scorer = RiskScorer(
        high_risk_threshold=alert_cfg.get("high_risk_threshold", 0.65),
        fall_threshold=alert_cfg.get("fall_threshold", 0.80),
        consecutive_required=alert_cfg.get("consecutive_windows_required", 2),
        cooldown_s=alert_cfg.get("alert_cooldown_s", 10.0),
    )
    _alert_engine = AlertEngine(log_path="logs/alerts.jsonl")

    logger.info("SafeMotion API started")
    yield
    logger.info("SafeMotion API shutting down")


app = FastAPI(
    title="SafeMotion Edge API",
    description=(
        "Real-time IMU-based worker safety risk inference. "
        "Accepts sensor windows and returns activity classification "
        "and short-horizon risk scores."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1e3
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
    return response


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    """Liveness + readiness probe."""
    model_path = _cfg["api"]["model_path"] if _cfg else "unknown"
    return HealthResponse(
        status="ok",
        model_loaded=_runtime is not None,
        model_path=model_path,
    )


@app.post("/predict", response_model=InferenceResponse, tags=["inference"])
async def predict(payload: WindowPayload):
    """Run risk inference on a single IMU window.

    The window should be a 2-D array of shape [T × C] where:
    - T = number of time samples (typically 50–200 for 1–2s at 50–100 Hz)
    - C = number of sensor channels (typically 6: acc_xyz + gyro_xyz)
    """
    if _runtime is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train and export a model first.",
        )

    window = np.array(payload.window, dtype=np.float32)
    result = _runtime.predict(window)

    scoring_event = _scorer.update(
        worker_id=payload.worker_id,
        raw_risk_score=result.risk_score,
        predicted_class=result.predicted_class,
    )
    alert_event = _alert_engine.process_scoring_event(scoring_event)

    return InferenceResponse(
        worker_id=payload.worker_id,
        predicted_class=result.predicted_class,
        risk_label=result.risk_label,
        probabilities=result.probabilities,
        risk_score=round(result.risk_score, 4),
        alert_level=scoring_event["alert_level"],
        alert_fired=scoring_event["alert_fired"],
        ema_risk_score=scoring_event["ema_risk_score"],
        latency_ms=result.latency_ms,
    )


@app.get("/stats/{worker_id}", tags=["monitoring"])
async def get_worker_stats(worker_id: str):
    """Return risk statistics for a specific worker."""
    if _scorer is None:
        raise HTTPException(status_code=503, detail="Scorer not initialised")
    return _scorer.get_statistics(worker_id)


@app.get("/alerts/summary", tags=["monitoring"])
async def get_alert_summary():
    """Return session-level alert counts."""
    if _alert_engine is None:
        raise HTTPException(status_code=503, detail="Alert engine not initialised")
    return _alert_engine.get_summary()


@app.get("/alerts/unacknowledged", tags=["monitoring"])
async def get_unacknowledged_alerts():
    """Return list of unacknowledged alerts."""
    if _alert_engine is None:
        raise HTTPException(status_code=503, detail="Alert engine not initialised")
    return [e.to_dict() for e in _alert_engine.get_unacknowledged()]


@app.post("/alerts/{alert_id}/acknowledge", tags=["monitoring"])
async def acknowledge_alert(alert_id: str):
    """Acknowledge an alert by ID."""
    if _alert_engine is None:
        raise HTTPException(status_code=503, detail="Alert engine not initialised")
    success = _alert_engine.acknowledge(alert_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return {"alert_id": alert_id, "acknowledged": True}


def run():
    """Entry-point for ``safemotion-serve`` CLI command."""
    import uvicorn

    cfg = load_config()
    api_cfg = cfg.get("api", {})
    uvicorn.run(
        "safemotion.api.app:app",
        host=api_cfg.get("host", "0.0.0.0"),
        port=api_cfg.get("port", 8000),
        workers=api_cfg.get("workers", 1),
        log_level="info",
    )


if __name__ == "__main__":
    run()
