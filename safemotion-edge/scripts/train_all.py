"""Main training orchestrator for SafeMotion Edge.

Runs the full end-to-end pipeline:
1. Load and preprocess all datasets (PAMAP2 + SisFall).
2. Window → feature extraction.
3. Train baseline (RF) and deep (TCN) models.
4. LOSO cross-validation evaluation.
5. Train risk prediction head on best backbone.
6. Save artefacts, reports, and processed data.

Usage:
    python scripts/train_all.py
    python scripts/train_all.py --model tcn --epochs 30
    python scripts/train_all.py --dataset pamap2 --quick
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from safemotion.data.loaders import PAMAP2Loader, SisFallLoader
from safemotion.data.preprocessing import (
    build_scaler,
    interpolate_missing,
    resample_signal,
)
from safemotion.data.windowing import (
    compute_window_params,
    sliding_windows,
    windows_to_arrays,
)
from safemotion.features.pipeline import extract_features, save_scaler
from safemotion.models import (
    BackboneWithRiskHead,
    build_random_forest,
    build_tcn,
    build_risk_head,
    build_lookahead_labels,
    save_model,
)
from safemotion.training import (
    aggregate_loso_metrics,
    compute_metrics,
    print_summary,
    run_loso_deep,
    run_loso_sklearn,
    save_report,
    train,
)
from safemotion.utils.config import load_config
from safemotion.utils.logging import setup_logging
from safemotion.utils.seed import set_seed

logger = logging.getLogger(__name__)


# ── Sensor columns used for modelling ─────────────────────────────────────
_PAMAP2_SENSOR_COLS = [
    "hand_acc16_x",  "hand_acc16_y",  "hand_acc16_z",
    "hand_gyro_x",   "hand_gyro_y",   "hand_gyro_z",
    "chest_acc16_x", "chest_acc16_y", "chest_acc16_z",
    "chest_gyro_x",  "chest_gyro_y",  "chest_gyro_z",
    "ankle_acc16_x", "ankle_acc16_y", "ankle_acc16_z",
    "ankle_gyro_x",  "ankle_gyro_y",  "ankle_gyro_z",
]

_SISFALL_SENSOR_COLS = [
    "adxl_x", "adxl_y", "adxl_z",
    "gyro_x", "gyro_y", "gyro_z",
]

# Minimal 6-channel subset aligned across datasets (acc+gyro primary)
_PRIMARY_COLS = [
    "acc_x", "acc_y", "acc_z",
    "gyro_x", "gyro_y", "gyro_z",
]


def load_pamap2(cfg: dict) -> pd.DataFrame:
    data_root = Path(cfg["data"]["root"])
    protocol_path = data_root / cfg["data"]["pamap2"]["path"]
    loader = PAMAP2Loader(protocol_path)
    df = loader.load()

    sensor_cols = [c for c in _PAMAP2_SENSOR_COLS if c in df.columns]
    df = interpolate_missing(df, sensor_cols)

    # Use hand IMU as primary (wrist = most deployment-practical location)
    df = df.rename(columns={
        "hand_acc16_x": "acc_x", "hand_acc16_y": "acc_y", "hand_acc16_z": "acc_z",
        "hand_gyro_x":  "gyro_x", "hand_gyro_y": "gyro_y", "hand_gyro_z":  "gyro_z",
    })

    needed = _PRIMARY_COLS + ["timestamp_s", "subject_id", "activity_id", "risk_label"]
    available = [c for c in needed if c in df.columns]
    return df[available]


def load_sisfall(cfg: dict) -> pd.DataFrame:
    data_root = Path(cfg["data"]["root"])
    sisfall_path = data_root / cfg["data"]["sisfall"]["path"]
    loader = SisFallLoader(sisfall_path)
    df = loader.load()
    df = df.rename(columns={"adxl_x": "acc_x", "adxl_y": "acc_y", "adxl_z": "acc_z"})
    needed = _PRIMARY_COLS + ["timestamp_s", "subject_id", "activity_id", "risk_label"]
    available = [c for c in needed if c in df.columns]
    # Offset subject IDs to avoid collisions with PAMAP2
    df["subject_id"] = df["subject_id"] + 200
    return df[available]


def build_windows(
    df: pd.DataFrame,
    cfg: dict,
    src_hz: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tgt_hz = cfg["preprocessing"]["resample_hz"]
    win_s = cfg["preprocessing"]["window_size_s"]
    overlap = cfg["preprocessing"]["overlap_ratio"]

    window_size, step_size = compute_window_params(win_s, overlap, tgt_hz)
    windows_list = []

    for subj_id in df["subject_id"].unique():
        subj_df = df[df["subject_id"] == subj_id].reset_index(drop=True)

        # Resample if needed
        if src_hz != tgt_hz:
            subj_df = resample_signal(subj_df, _PRIMARY_COLS, src_hz, tgt_hz)

        for win in sliding_windows(
            subj_df,
            sensor_cols=[c for c in _PRIMARY_COLS if c in subj_df.columns],
            window_size=window_size,
            step_size=step_size,
        ):
            windows_list.append(win)

    if not windows_list:
        raise RuntimeError("No windows produced — check sensor columns and data.")

    X, y_risk, y_activity, subjects = windows_to_arrays(windows_list)
    return X, y_risk, subjects


def main(args: argparse.Namespace) -> None:
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO, log_file="logs/train.log")
    cfg = load_config()
    set_seed(cfg["project"]["seed"])

    artifacts = ROOT / "artifacts"
    models_dir = artifacts / "models"
    onnx_dir = artifacts / "onnx"
    reports_dir = artifacts / "reports"
    data_processed = ROOT / "data" / "processed"
    for d in [models_dir, onnx_dir, reports_dir, data_processed, ROOT / "logs"]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    logger.info("Loading PAMAP2 ...")
    df_pamap = load_pamap2(cfg)
    df_pamap.to_parquet(data_processed / "pamap2.parquet", index=False)

    logger.info("Loading SisFall ...")
    df_sisfall = load_sisfall(cfg)
    df_sisfall.to_parquet(data_processed / "sisfall.parquet", index=False)

    # ── Build windows ──────────────────────────────────────────────────────
    logger.info("Building windows (PAMAP2) ...")
    X_p, y_p, subj_p = build_windows(df_pamap, cfg, src_hz=100)

    logger.info("Building windows (SisFall) ...")
    X_s, y_s, subj_s = build_windows(df_sisfall, cfg, src_hz=200)

    # Combine
    X = np.concatenate([X_p, X_s], axis=0)
    y = np.concatenate([y_p, y_s], axis=0)
    subjects = np.concatenate([subj_p, subj_s], axis=0)

    logger.info(
        "Combined dataset: X=%s  classes=%s",
        X.shape,
        dict(zip(*np.unique(y, return_counts=True))),
    )

    # ── Feature extraction (for classical ML) ─────────────────────────────
    if args.model in ("rf", "all"):
        logger.info("Extracting features for Random Forest ...")
        from safemotion.features.pipeline import extract_features
        X_feat = extract_features(
            # Reconstruct Window objects for feature pipeline
            _arrays_to_windows(X, y, subjects),
            fs_hz=cfg["preprocessing"]["resample_hz"],
        )

        logger.info("Running LOSO CV — Random Forest ...")
        rf_pipeline = build_random_forest(cfg)
        rf_folds = run_loso_sklearn(rf_pipeline, X_feat, y, subjects)
        rf_agg = aggregate_loso_metrics(rf_folds)
        logger.info("RF LOSO aggregate: %s", rf_agg)

        # Train final RF on all data
        rf_pipeline.fit(X_feat, y)
        save_model(rf_pipeline, models_dir / "random_forest.pkl")
        save_scaler(
            rf_pipeline.named_steps["scaler"], models_dir / "rf_scaler.pkl"
        )
        save_report({}, {}, reports_dir / "random_forest.json", "RandomForest")

    # ── Deep model ─────────────────────────────────────────────────────────
    if args.model in ("tcn", "all"):
        logger.info("Running LOSO CV — TCN ...")

        if args.quick:
            cfg["training"]["epochs"] = 5
        if args.epochs:
            cfg["training"]["epochs"] = args.epochs

        tcn_folds = run_loso_deep(
            model_builder=build_tcn,
            X=X,
            y=y,
            subjects=subjects,
            cfg=cfg,
            save_dir=models_dir / "tcn_loso",
        )
        tcn_agg = aggregate_loso_metrics(tcn_folds)
        logger.info("TCN LOSO aggregate: %s", tcn_agg)

        # Train final TCN on all data
        logger.info("Training final TCN on full dataset ...")
        final_tcn = build_tcn(cfg)
        # Use 90% for train, 10% for validation
        n = len(X)
        split = int(0.9 * n)
        history = train(
            final_tcn, X[:split], y[:split], X[split:], y[split:],
            cfg=cfg, save_dir=models_dir / "tcn_final",
        )

        import torch
        torch.save(final_tcn.state_dict(), models_dir / "tcn_final.pt")

        # Evaluate on hold-out
        import torch
        device = "cpu"
        final_tcn.eval()
        with torch.no_grad():
            X_t = torch.tensor(X[split:], dtype=torch.float32)
            logits = final_tcn(X_t)
            y_pred = logits.argmax(1).numpy()
            y_prob = torch.softmax(logits, dim=1).numpy()
        metrics = compute_metrics(y[split:], y_pred, y_prob)
        print_summary(metrics, "TCN Final")
        save_report(metrics, history, reports_dir / "tcn.json", "TCN")

        # ── Risk prediction head ───────────────────────────────────────────
        logger.info("Training risk prediction head ...")
        _train_risk_head(final_tcn, X, y, cfg, models_dir, reports_dir)

        # ── Export ONNX ────────────────────────────────────────────────────
        logger.info("Exporting to ONNX ...")
        _export_models(final_tcn, cfg, onnx_dir)

    logger.info("Training complete. Artefacts in: %s", artifacts)


def _arrays_to_windows(X, y, subjects):
    """Convert arrays back to Window objects for feature pipeline."""
    from safemotion.data.windowing import Window
    return [
        Window(
            data=X[i],
            activity_id=0,
            risk_label=int(y[i]),
            subject_id=int(subjects[i]),
            start_idx=i,
        )
        for i in range(len(X))
    ]


def _train_risk_head(backbone, X, y, cfg, models_dir, reports_dir):
    import torch
    from safemotion.training.trainer import _resolve_device, _build_dataloader, EarlyStopping
    import torch.nn as nn
    from torch.optim import AdamW

    lookahead = cfg.get("risk", {}).get("lookahead_windows", 3)
    y_risk_ahead = build_lookahead_labels(y, lookahead=lookahead)

    device = _resolve_device(cfg.get("training", {}).get("device", "auto"))
    backbone = backbone.to(device)

    emb_dim = backbone.gap(
        backbone.network(
            torch.zeros(1, X.shape[2], X.shape[1]).to(device)
        )
    ).squeeze(-1).shape[-1]

    risk_head = build_risk_head(cfg, emb_dim).to(device)

    # Freeze backbone
    for p in backbone.parameters():
        p.requires_grad_(False)

    optimizer = AdamW(risk_head.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([y_risk_ahead.sum() / (len(y_risk_ahead) - y_risk_ahead.sum() + 1e-6)]).to(device)
    )
    early_stop = EarlyStopping(patience=5)

    split = int(0.9 * len(X))
    loader = _build_dataloader(X[:split], y_risk_ahead[:split].astype(int), 64, shuffle=True)
    val_loader = _build_dataloader(X[split:], y_risk_ahead[split:].astype(int), 64, shuffle=False)

    for epoch in range(20):
        risk_head.train()
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.float().to(device)
            optimizer.zero_grad()
            emb = backbone.feature_embedding(X_b)
            logit = risk_head(emb)
            loss = criterion(logit, y_b)
            loss.backward()
            optimizer.step()

        risk_head.eval()
        val_losses = []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.float().to(device)
                emb = backbone.feature_embedding(X_b)
                logit = risk_head(emb)
                val_losses.append(criterion(logit, y_b).item())
        val_loss = float(np.mean(val_losses))
        logger.info("Risk head epoch %d | val_loss=%.4f", epoch + 1, val_loss)
        if early_stop.step(-val_loss):
            break

    torch.save(risk_head.state_dict(), models_dir / "risk_head.pt")
    logger.info("Risk head saved")


def _export_models(model, cfg, onnx_dir):
    from safemotion.inference.quantizer import export_onnx, quantize_dynamic_onnx, verify_onnx_output
    infer_cfg = cfg.get("inference", {})
    input_shape = tuple(infer_cfg.get("benchmark", {}).get("input_shape", [1, 100, 6]))

    fp32_path = export_onnx(model, input_shape, onnx_dir / "tcn_fp32.onnx", opset=17)
    verify_onnx_output(model, fp32_path, input_shape)
    quantize_dynamic_onnx(fp32_path, onnx_dir / "tcn_quantized.onnx")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SafeMotion training pipeline")
    p.add_argument("--model", choices=["rf", "tcn", "all"], default="all")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="5-epoch quick run for testing")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
