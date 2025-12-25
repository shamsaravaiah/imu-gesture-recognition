"""Evaluation metrics, confusion matrix, and report generation.

Produces the artefacts needed for the technical presentation:
- Per-class precision / recall / F1
- Confusion matrix (normalised and raw)
- Alert-simulation metrics (false alarm rate, missed detection rate)
- Cross-dataset transfer accuracy
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

_RISK_NAMES = {0: "normal", 1: "high_risk", 2: "fall"}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute full evaluation metric suite.

    Parameters
    ----------
    y_true: ground-truth labels
    y_pred: predicted class indices
    y_prob: predicted probabilities (n_samples, n_classes); used for AUC

    Returns
    -------
    Dictionary of metrics suitable for JSON serialisation.
    """
    classes = sorted(np.unique(y_true).tolist())
    labels = [_RISK_NAMES.get(c, str(c)) for c in classes]

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )

    metrics: dict[str, Any] = {
        "accuracy": float((y_true == y_pred).mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {},
    }

    for cls, name, p, r, f, s in zip(classes, labels, prec, rec, f1, support):
        metrics["per_class"][name] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }

    if y_prob is not None and len(classes) == 3:
        try:
            metrics["roc_auc_ovr"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        except ValueError:
            pass

    # Safety-critical derived metrics
    # False alarm rate: predicted high_risk/fall when actually normal
    # Missed detection: predicted normal when actually high_risk/fall
    is_positive_true = y_true >= 1
    is_positive_pred = y_pred >= 1
    if is_positive_true.any():
        tp = (is_positive_true & is_positive_pred).sum()
        fn = (is_positive_true & ~is_positive_pred).sum()
        fp = (~is_positive_true & is_positive_pred).sum()
        tn = (~is_positive_true & ~is_positive_pred).sum()

        metrics["safety"] = {
            "sensitivity": float(tp / (tp + fn + 1e-9)),
            "specificity": float(tn / (tn + fp + 1e-9)),
            "false_alarm_rate": float(fp / (fp + tn + 1e-9)),
            "missed_detection_rate": float(fn / (fn + tp + 1e-9)),
        }

    return metrics


def confusion_matrix_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalise: bool = True,
) -> pd.DataFrame:
    """Return confusion matrix as a labelled DataFrame."""
    classes = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
    labels = [_RISK_NAMES.get(c, str(c)) for c in classes]
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    if normalise:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)
    return pd.DataFrame(cm, index=labels, columns=labels)


def save_report(
    metrics: dict[str, Any],
    history: dict[str, list],
    save_path: Path | str,
    model_name: str = "model",
) -> None:
    """Persist evaluation metrics and training history to JSON."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": model_name, "metrics": metrics, "history": history}
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Evaluation report saved → %s", path)


def print_summary(metrics: dict[str, Any], model_name: str = "model") -> None:
    """Print a human-readable summary table to stdout."""
    logger.info("=" * 60)
    logger.info("Model: %s", model_name)
    logger.info("Accuracy:    %.4f", metrics["accuracy"])
    logger.info("F1 Macro:    %.4f", metrics["f1_macro"])
    logger.info("F1 Weighted: %.4f", metrics["f1_weighted"])
    for cls, vals in metrics.get("per_class", {}).items():
        logger.info(
            "  %-12s  P=%.3f  R=%.3f  F1=%.3f  n=%d",
            cls, vals["precision"], vals["recall"], vals["f1"], vals["support"],
        )
    if "safety" in metrics:
        s = metrics["safety"]
        logger.info(
            "Safety: sensitivity=%.3f  specificity=%.3f  "
            "false_alarm=%.3f  missed=%.3f",
            s["sensitivity"], s["specificity"],
            s["false_alarm_rate"], s["missed_detection_rate"],
        )
    logger.info("=" * 60)
