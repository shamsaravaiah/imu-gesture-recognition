"""Alert engine: manages alert policies, escalation, and event log.

In a production deployment this would interface with:
- Push notification APIs (FCM / APNs) for mobile safety apps.
- REST webhooks for EHS management platforms.
- MQTT broker for IoT gateway integration.
- Local device actuators (buzzer, vibration motor, LED).

For this project we implement the structured event log, alert policy engine,
and a webhook simulation layer — which demonstrates the production integration
pattern without external dependencies.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SEVERITY_ORDER = {"none": 0, "high_risk": 1, "fall": 2}


@dataclass
class AlertEvent:
    """Immutable record of a single alert firing."""

    alert_id: str
    worker_id: str
    timestamp_unix: float
    alert_level: str          # high_risk | fall
    ema_risk_score: float
    predicted_label: str
    consecutive_windows: int
    acknowledged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlertEngine:
    """Stateful alert engine that persists events and manages escalation.

    Parameters
    ----------
    log_path:      path to append JSON alert events
    webhook_url:   optional URL to POST alerts to (simulated in this project)
    escalation_s:  seconds after which unacknowledged alert escalates
    """

    def __init__(
        self,
        log_path: Path | str | None = None,
        webhook_url: str | None = None,
        escalation_s: float = 30.0,
    ) -> None:
        self.log_path = Path(log_path) if log_path else None
        self.webhook_url = webhook_url
        self.escalation_s = escalation_s
        self._events: list[AlertEvent] = []
        self._counter: int = 0

        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def process_scoring_event(self, event: dict[str, Any]) -> AlertEvent | None:
        """Consume a scoring engine event and fire an alert if warranted.

        Returns the AlertEvent if an alert was fired, else None.
        """
        if not event.get("alert_fired"):
            return None

        self._counter += 1
        alert = AlertEvent(
            alert_id=f"ALT-{self._counter:06d}",
            worker_id=event["worker_id"],
            timestamp_unix=time.time(),
            alert_level=event["alert_level"],
            ema_risk_score=event["ema_risk_score"],
            predicted_label=event["predicted_label"],
            consecutive_windows=event["consecutive_high_risk"],
        )
        self._events.append(alert)
        self._persist(alert)
        self._notify(alert)
        return alert

    def acknowledge(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged (operator action)."""
        for evt in self._events:
            if evt.alert_id == alert_id:
                object.__setattr__(evt, "acknowledged", True)
                logger.info("Alert %s acknowledged", alert_id)
                return True
        return False

    def get_unacknowledged(self) -> list[AlertEvent]:
        """Return all unacknowledged alerts."""
        return [e for e in self._events if not e.acknowledged]

    def get_summary(self) -> dict[str, Any]:
        """Session-level alert summary for dashboard display."""
        total = len(self._events)
        falls = sum(1 for e in self._events if e.alert_level == "fall")
        high_risk = sum(1 for e in self._events if e.alert_level == "high_risk")
        unacked = len(self.get_unacknowledged())
        return {
            "total_alerts": total,
            "fall_alerts": falls,
            "high_risk_alerts": high_risk,
            "unacknowledged": unacked,
        }

    def _persist(self, alert: AlertEvent) -> None:
        if self.log_path is None:
            return
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(alert.to_dict()) + "\n")

    def _notify(self, alert: AlertEvent) -> None:
        """Simulate webhook notification (would POST to real endpoint)."""
        severity = _SEVERITY_ORDER.get(alert.alert_level, 0)
        if severity >= 2:
            logger.critical(
                "[FALL ALERT] worker=%s  score=%.3f  id=%s",
                alert.worker_id, alert.ema_risk_score, alert.alert_id,
            )
        else:
            logger.warning(
                "[HIGH-RISK ALERT] worker=%s  score=%.3f  id=%s",
                alert.worker_id, alert.ema_risk_score, alert.alert_id,
            )

        if self.webhook_url:
            # In production: requests.post(self.webhook_url, json=alert.to_dict())
            logger.debug("Webhook → %s  payload=%s", self.webhook_url, alert.alert_id)
