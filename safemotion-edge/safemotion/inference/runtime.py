"""Edge runtime: real-time inference wrapper for ONNX models.

This module is the innermost inference layer — what actually runs on the
device continuously, consuming each new window from the sensor stream.

Responsibilities:
- Load the quantized ONNX model once at startup.
- Run inference on a single window in < 50ms.
- Return structured InferenceResult including probabilities.
- Raise clearly documented exceptions for operational errors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_RISK_LABELS = {0: "normal", 1: "high_risk", 2: "fall"}


@dataclass(frozen=True)
class InferenceResult:
    """Structured output from a single window inference."""

    predicted_class: int
    risk_label: str
    probabilities: dict[str, float]
    risk_score: float          # P(class >= 1) = P(high_risk) + P(fall)
    latency_ms: float


class EdgeRuntime:
    """Singleton-style ONNX runtime wrapper.

    Load once, call ``predict`` continuously.

    Parameters
    ----------
    onnx_path: path to the (optionally quantized) .onnx model
    input_name: ONNX graph input tensor name (default: 'imu_window')
    """

    def __init__(
        self,
        onnx_path: Path | str,
        input_name: str = "imu_window",
    ) -> None:
        import onnxruntime as ort

        self._path = Path(onnx_path)
        if not self._path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self._path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(self._path), sess_options=opts)
        self._input_name = input_name

        logger.info(
            "EdgeRuntime loaded: %s (%.2f MB)",
            self._path.name,
            self._path.stat().st_size / 1e6,
        )

    def predict(self, window: np.ndarray) -> InferenceResult:
        """Run inference on a single window.

        Parameters
        ----------
        window: (T, C) float32 array — a single sensor window

        Returns
        -------
        InferenceResult with class, probabilities, and risk score.
        """
        import time

        if window.ndim == 2:
            window = window[np.newaxis]   # add batch dim → (1, T, C)

        window = window.astype(np.float32)

        t0 = time.perf_counter()
        logits = self._session.run(None, {self._input_name: window})[0]   # (1, n_classes)
        latency_ms = (time.perf_counter() - t0) * 1e3

        probs = _softmax(logits[0])
        predicted = int(probs.argmax())

        return InferenceResult(
            predicted_class=predicted,
            risk_label=_RISK_LABELS.get(predicted, "unknown"),
            probabilities={_RISK_LABELS[i]: float(probs[i]) for i in range(len(probs))},
            risk_score=float(probs[1:].sum()),   # P(high_risk) + P(fall)
            latency_ms=round(latency_ms, 3),
        )


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max()
    exp_x = np.exp(shifted)
    return exp_x / exp_x.sum()
