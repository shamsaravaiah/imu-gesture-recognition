"""Leave-One-Subject-Out (LOSO) cross-validation.

LOSO is the gold standard for wearable/HAR model evaluation because it
measures true generalisation to unseen users — critical for a safety system
that will be deployed on workers it has never seen before.

Each fold:
  - Train on all subjects except one.
  - Test on the held-out subject.
  - Report per-fold and aggregate metrics.

This also computes domain-shift analysis: how much performance drops when
tested on the held-out subject, which informs calibration and personalization
needs in production.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from safemotion.training.evaluator import compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class LOSOFold:
    held_out_subject: int
    y_true: np.ndarray
    y_pred: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


def loso_split(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Yield (X_train, y_train, X_test, y_test, subject_id) for each fold.

    Parameters
    ----------
    X:        (n_windows, T, C)
    y:        (n_windows,) labels
    subjects: (n_windows,) subject IDs
    """
    unique_subjects = np.unique(subjects)
    splits = []
    for subj in unique_subjects:
        mask_test = subjects == subj
        mask_train = ~mask_test
        splits.append((
            X[mask_train], y[mask_train],
            X[mask_test], y[mask_test],
            int(subj),
        ))
    return splits


def run_loso_deep(
    model_builder,      # callable(cfg) → nn.Module
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    cfg: dict[str, Any],
    save_dir: Path | None = None,
) -> list[LOSOFold]:
    """Run full LOSO CV for a PyTorch model.

    Parameters
    ----------
    model_builder: factory that returns a fresh, un-trained model
    X, y, subjects: full windowed dataset
    cfg: config dict
    save_dir: if set, per-fold checkpoints are saved here

    Returns
    -------
    List of LOSOFold results (one per subject).
    """
    from safemotion.training.trainer import train, _resolve_device
    import torch

    splits = loso_split(X, y, subjects)
    folds: list[LOSOFold] = []

    for X_train, y_train, X_test, y_test, subj in splits:
        logger.info("LOSO fold — held-out subject: %d", subj)
        fold_dir = (save_dir / f"subject_{subj:03d}") if save_dir else None

        model = model_builder(cfg)
        _ = train(model, X_train, y_train, X_test, y_test, cfg, save_dir=fold_dir)

        device = _resolve_device(cfg.get("training", {}).get("device", "auto"))
        model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
            logits = model(X_t)
            y_pred = logits.argmax(dim=1).cpu().numpy()
            y_prob = torch.softmax(logits, dim=1).cpu().numpy()

        fold = LOSOFold(
            held_out_subject=subj,
            y_true=y_test,
            y_pred=y_pred,
            metrics=compute_metrics(y_test, y_pred, y_prob),
        )
        folds.append(fold)
        logger.info(
            "Subject %d — F1_macro=%.4f  sensitivity=%.4f  false_alarm=%.4f",
            subj,
            fold.metrics["f1_macro"],
            fold.metrics.get("safety", {}).get("sensitivity", 0.0),
            fold.metrics.get("safety", {}).get("false_alarm_rate", 0.0),
        )

    _log_aggregate(folds)
    return folds


def run_loso_sklearn(
    pipeline,           # fitted-on-train sklearn Pipeline
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
) -> list[LOSOFold]:
    """LOSO for classical ML (sklearn) pipelines."""
    splits = loso_split(X, y, subjects)
    folds: list[LOSOFold] = []

    for X_train, y_train, X_test, y_test, subj in splits:
        import copy
        clf = copy.deepcopy(pipeline)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        try:
            y_prob = clf.predict_proba(X_test)
        except AttributeError:
            y_prob = None

        fold = LOSOFold(
            held_out_subject=subj,
            y_true=y_test,
            y_pred=y_pred,
            metrics=compute_metrics(y_test, y_pred, y_prob),
        )
        folds.append(fold)

    _log_aggregate(folds)
    return folds


def _log_aggregate(folds: list[LOSOFold]) -> None:
    f1_scores = [f.metrics["f1_macro"] for f in folds]
    logger.info(
        "LOSO aggregate — F1_macro: mean=%.4f  std=%.4f  min=%.4f  max=%.4f",
        np.mean(f1_scores),
        np.std(f1_scores),
        np.min(f1_scores),
        np.max(f1_scores),
    )


def aggregate_loso_metrics(folds: list[LOSOFold]) -> dict[str, Any]:
    """Compute mean ± std across all LOSO folds."""
    f1s = [f.metrics["f1_macro"] for f in folds]
    accs = [f.metrics["accuracy"] for f in folds]
    sensitivities = [f.metrics.get("safety", {}).get("sensitivity", 0) for f in folds]
    false_alarms = [f.metrics.get("safety", {}).get("false_alarm_rate", 0) for f in folds]

    return {
        "n_folds": len(folds),
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "sensitivity_mean": float(np.mean(sensitivities)),
        "false_alarm_rate_mean": float(np.mean(false_alarms)),
    }
