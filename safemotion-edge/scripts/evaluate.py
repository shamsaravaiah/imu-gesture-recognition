"""Cross-dataset generalisation evaluation on UCI-HAR.

Tests a trained TCN (trained on PAMAP2 + SisFall) against UCI-HAR —
the gold-standard generalisation test for wearable ML.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from safemotion.data.loaders import UCIHARLoader
from safemotion.data.windowing import compute_window_params, sliding_windows, windows_to_arrays
from safemotion.models import build_tcn
from safemotion.training import compute_metrics, print_summary, save_report
from safemotion.utils.config import load_config
from safemotion.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_UCIHAR_SENSOR_COLS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
]


def main() -> None:
    setup_logging(logging.INFO)
    cfg = load_config()

    ckpt_path = ROOT / "artifacts" / "models" / "tcn_final.pt"
    if not ckpt_path.exists():
        logger.error("No trained TCN found at %s. Run train_all.py first.", ckpt_path)
        return

    # Load UCI-HAR
    ucihar_path = Path(cfg["data"]["root"]) / cfg["data"]["ucihar"]["path"]
    loader = UCIHARLoader(ucihar_path)
    df = loader.load()

    # Build windows
    window_size, step_size = compute_window_params(
        cfg["preprocessing"]["window_size_s"],
        cfg["preprocessing"]["overlap_ratio"],
        cfg["data"]["ucihar"]["sampling_rate_hz"],
    )

    windows = list(
        sliding_windows(
            df,
            sensor_cols=[c for c in _UCIHAR_SENSOR_COLS if c in df.columns],
            window_size=window_size,
            step_size=step_size,
        )
    )
    X, y_risk, _, _ = windows_to_arrays(windows)

    # Load model
    model = build_tcn(cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32)
        logits = model(X_t)
        y_pred = logits.argmax(1).numpy()
        y_prob = torch.softmax(logits, dim=1).numpy()

    metrics = compute_metrics(y_risk, y_pred, y_prob)
    print_summary(metrics, "TCN on UCI-HAR (cross-dataset)")
    save_report(
        metrics, {},
        ROOT / "artifacts" / "reports" / "tcn_ucihar_transfer.json",
        "TCN-UCI-HAR-Transfer",
    )


if __name__ == "__main__":
    main()
