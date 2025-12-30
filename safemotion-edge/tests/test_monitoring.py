"""Unit tests for risk scorer and alert engine."""

import pytest
from safemotion.monitoring.risk_scorer import RiskScorer
from safemotion.monitoring.alert_engine import AlertEngine


def test_risk_scorer_no_alert_on_normal():
    scorer = RiskScorer(high_risk_threshold=0.65, consecutive_required=2)
    event = scorer.update("w1", raw_risk_score=0.1, predicted_class=0)
    assert not event["alert_fired"]
    assert event["alert_level"] == "none"


def test_risk_scorer_fires_after_consecutive():
    scorer = RiskScorer(
        high_risk_threshold=0.50,
        consecutive_required=2,
        ema_alpha=1.0,   # no smoothing for deterministic test
    )
    scorer.update("w1", 0.8, 1)   # first above threshold
    event = scorer.update("w1", 0.9, 1)  # second → should fire
    assert event["alert_fired"]
    assert event["alert_level"] in ("high_risk", "fall")


def test_risk_scorer_cooldown():
    scorer = RiskScorer(
        high_risk_threshold=0.50,
        consecutive_required=1,
        ema_alpha=1.0,
        cooldown_s=5.0,
        window_duration_s=1.0,
    )
    scorer.update("w1", 0.9, 2)   # fires
    event = scorer.update("w1", 0.9, 2)   # in cooldown — should NOT fire again
    assert not event["alert_fired"]


def test_risk_scorer_statistics():
    scorer = RiskScorer()
    for _ in range(10):
        scorer.update("w2", 0.1, 0)
    stats = scorer.get_statistics("w2")
    assert stats["total_windows"] == 10
    assert "avg_recent_ema" in stats


def test_alert_engine_persist(tmp_path):
    log_file = tmp_path / "alerts.jsonl"
    engine = AlertEngine(log_path=log_file)
    event = {
        "alert_fired": True,
        "worker_id": "w1",
        "alert_level": "high_risk",
        "ema_risk_score": 0.75,
        "predicted_label": "high_risk",
        "consecutive_high_risk": 2,
    }
    alert = engine.process_scoring_event(event)
    assert alert is not None
    assert log_file.exists()
    summary = engine.get_summary()
    assert summary["total_alerts"] == 1


def test_alert_engine_acknowledge(tmp_path):
    engine = AlertEngine(log_path=tmp_path / "a.jsonl")
    event = {
        "alert_fired": True,
        "worker_id": "w1",
        "alert_level": "fall",
        "ema_risk_score": 0.9,
        "predicted_label": "fall",
        "consecutive_high_risk": 3,
    }
    alert = engine.process_scoring_event(event)
    assert engine.get_unacknowledged()
    engine.acknowledge(alert.alert_id)
    assert not engine.get_unacknowledged()
