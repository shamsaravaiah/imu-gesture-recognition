"""Stateful risk scorer for continuous stream inference.

Maintains a rolling window of recent inference results and computes
a smoothed, temporally-stable risk score.  This prevents alert flicker
(false alarms from a single noisy window) while preserving sensitivity.

Design:
- Exponential moving average (EMA) on the raw risk score.
- Consecutive-window threshold: alert only fires after N windows exceed threshold.
- Cooldown period: prevents alert spam and alert fatigue.

This component runs on the edge device alongside the ONNX runtime.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_RISK_LEVELS = {0: "normal", 1: "high_risk", 2: "fall"}


@dataclass
class RiskState:
    """Current state of the risk scorer for one worker."""

    worker_id: str
    ema_risk_score: float = 0.0
    recent_scores: deque = field(default_factory=lambda: deque(maxlen=10))
    consecutive_high_risk: int = 0
    alert_active: bool = False
    total_windows: int = 0
    total_alerts: int = 0


class RiskScorer:
    """Stateful, streaming risk score processor.

    Parameters
    ----------
    high_risk_threshold: EMA score above which a window is "high risk"
    fall_threshold:      EMA score above which a window is a "fall" risk
    consecutive_required: windows above threshold before alert fires
    ema_alpha:           EMA smoothing factor (0 = fully smooth, 1 = raw)
    cooldown_s:          seconds before re-alerting after alert resolves
    window_duration_s:   duration of each window (to compute cooldown in windows)
    """

    def __init__(
        self,
        high_risk_threshold: float = 0.65,
        fall_threshold: float = 0.80,
        consecutive_required: int = 2,
        ema_alpha: float = 0.4,
        cooldown_s: float = 10.0,
        window_duration_s: float = 1.0,
    ) -> None:
        self.high_risk_threshold = high_risk_threshold
        self.fall_threshold = fall_threshold
        self.consecutive_required = consecutive_required
        self.ema_alpha = ema_alpha
        self.cooldown_windows = max(1, int(cooldown_s / window_duration_s))
        self._states: dict[str, RiskState] = {}
        self._cooldown_counters: dict[str, int] = {}

    def _get_state(self, worker_id: str) -> RiskState:
        if worker_id not in self._states:
            self._states[worker_id] = RiskState(worker_id=worker_id)
            self._cooldown_counters[worker_id] = 0
        return self._states[worker_id]

    def update(
        self,
        worker_id: str,
        raw_risk_score: float,
        predicted_class: int,
    ) -> dict[str, Any]:
        """Process one inference result and return a scoring event.

        Parameters
        ----------
        worker_id:       unique identifier for the worker/device
        raw_risk_score:  P(high_risk) + P(fall) from the model
        predicted_class: argmax predicted class (0/1/2)

        Returns
        -------
        Event dict with smoothed score, alert status, and metadata.
        """
        state = self._get_state(worker_id)
        state.total_windows += 1

        # EMA smoothing
        state.ema_risk_score = (
            self.ema_alpha * raw_risk_score
            + (1.0 - self.ema_alpha) * state.ema_risk_score
        )
        state.recent_scores.append(state.ema_risk_score)

        # Cooldown management
        in_cooldown = self._cooldown_counters[worker_id] > 0
        if in_cooldown:
            self._cooldown_counters[worker_id] -= 1

        # Determine alert level
        alert_level = "none"
        if state.ema_risk_score >= self.fall_threshold:
            state.consecutive_high_risk += 1
            alert_level = "fall"
        elif state.ema_risk_score >= self.high_risk_threshold:
            state.consecutive_high_risk += 1
            alert_level = "high_risk"
        else:
            state.consecutive_high_risk = 0
            state.alert_active = False

        should_alert = (
            state.consecutive_high_risk >= self.consecutive_required
            and not in_cooldown
        )

        if should_alert and not state.alert_active:
            state.alert_active = True
            state.total_alerts += 1
            self._cooldown_counters[worker_id] = self.cooldown_windows
            logger.warning(
                "ALERT [%s] worker=%s  level=%s  ema_score=%.3f  "
                "consecutive=%d",
                alert_level.upper(),
                worker_id,
                alert_level,
                state.ema_risk_score,
                state.consecutive_high_risk,
            )
        elif not should_alert:
            state.alert_active = False

        return {
            "worker_id": worker_id,
            "window_index": state.total_windows,
            "raw_risk_score": round(raw_risk_score, 4),
            "ema_risk_score": round(state.ema_risk_score, 4),
            "predicted_class": predicted_class,
            "predicted_label": _RISK_LEVELS.get(predicted_class, "unknown"),
            "alert_level": alert_level if should_alert else "none",
            "alert_fired": should_alert,
            "consecutive_high_risk": state.consecutive_high_risk,
            "in_cooldown": in_cooldown,
            "total_alerts": state.total_alerts,
        }

    def get_statistics(self, worker_id: str) -> dict[str, Any]:
        """Return summary statistics for a worker's session."""
        if worker_id not in self._states:
            return {}
        state = self._states[worker_id]
        recent = list(state.recent_scores)
        return {
            "worker_id": worker_id,
            "total_windows": state.total_windows,
            "total_alerts": state.total_alerts,
            "alert_rate": round(state.total_alerts / max(1, state.total_windows), 4),
            "avg_recent_ema": round(sum(recent) / max(1, len(recent)), 4),
            "max_recent_ema": round(max(recent, default=0.0), 4),
            "current_ema": round(state.ema_risk_score, 4),
        }
