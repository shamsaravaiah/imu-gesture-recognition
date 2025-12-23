"""Classical ML baseline models: Random Forest and XGBoost.

These serve two purposes:
1. Provide a fast sanity-check before training deep models.
2. Act as a competitive baseline in the ablation table.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def build_random_forest(cfg: dict[str, Any]) -> Pipeline:
    """Return a scikit-learn Pipeline: StandardScaler → RandomForestClassifier."""
    rf_cfg = cfg.get("models", {}).get("baseline", {})
    rf = RandomForestClassifier(
        n_estimators=rf_cfg.get("n_estimators", 300),
        max_depth=rf_cfg.get("max_depth", 12),
        class_weight=rf_cfg.get("class_weight", "balanced"),
        n_jobs=rf_cfg.get("n_jobs", -1),
        random_state=cfg.get("project", {}).get("seed", 42),
    )
    return Pipeline([("scaler", StandardScaler()), ("clf", rf)])


def build_xgboost(cfg: dict[str, Any]) -> Any:
    """Return an XGBoost multi-class classifier wrapped in a sklearn Pipeline."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("xgboost is not installed. Run: pip install xgboost") from exc

    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=cfg.get("project", {}).get("seed", 42),
    )
    return Pipeline([("scaler", StandardScaler()), ("clf", xgb)])


def save_model(model, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(model, fh)
    logger.info("Model saved → %s", path)


def load_model(path: Path | str):
    with open(Path(path), "rb") as fh:
        return pickle.load(fh)
