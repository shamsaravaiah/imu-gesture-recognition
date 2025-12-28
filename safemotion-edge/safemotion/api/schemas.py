"""Pydantic request/response schemas for the SafeMotion API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class WindowPayload(BaseModel):
    """A single IMU window sent by an edge device for inference."""

    worker_id: str = Field(..., description="Unique worker/device identifier")
    window: list[list[float]] = Field(
        ...,
        description="2-D array [T × C] of sensor samples (float32)",
    )
    channel_names: list[str] | None = Field(
        default=None,
        description="Optional ordered channel labels for validation",
    )
    timestamp_unix: float | None = Field(
        default=None,
        description="Unix timestamp of window start (optional, for logging)",
    )

    @field_validator("window")
    @classmethod
    def validate_window(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) == 0:
            raise ValueError("window must not be empty")
        n_ch = len(v[0])
        for row in v:
            if len(row) != n_ch:
                raise ValueError("All rows must have the same number of channels")
        return v


class InferenceResponse(BaseModel):
    """Model output returned to the calling device or cloud gateway."""

    worker_id: str
    predicted_class: int
    risk_label: str
    probabilities: dict[str, float]
    risk_score: float = Field(..., description="P(high_risk) + P(fall)")
    alert_level: str = Field(..., description="none | high_risk | fall")
    alert_fired: bool
    ema_risk_score: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    version: str = "1.0.0"


class BenchmarkResponse(BaseModel):
    results: list[dict[str, Any]]
