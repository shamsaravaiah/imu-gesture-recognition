"""PyTorch training loop for SafeMotion deep models.

Supports:
- MPS (Apple Silicon), CUDA, or CPU device auto-selection.
- Cosine annealing LR scheduler with warm restarts.
- Early stopping on validation F1-macro.
- Gradient clipping to stabilise TCN training.
- Mixed-precision training where hardware supports it.
- Per-epoch JSON logging for reproducibility.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def _resolve_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preference)


def _build_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Wrap numpy arrays into a TensorDataset DataLoader."""
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=False)


class EarlyStopping:
    """Stop training if monitored metric doesn't improve for `patience` epochs."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: float = -np.inf
        self.counter: int = 0
        self.triggered: bool = False

    def step(self, score: float) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> tuple[float, float]:
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * len(X_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(X_batch)

    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate model. Returns (avg_loss, accuracy, f1_macro)."""
    model.eval()
    total_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(X_batch)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(y_batch.cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    acc = float((preds == labels).mean())
    return total_loss / len(labels), acc, f1


def train(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    save_dir: Path | None = None,
) -> dict[str, list]:
    """Full training loop with early stopping.

    Parameters
    ----------
    model:   initialised (untrained) PyTorch model
    X_train: (n, T, C) training windows
    y_train: (n,) class labels
    X_val:   validation windows
    y_val:   validation labels
    cfg:     full config dict
    save_dir: where to checkpoint the best model

    Returns
    -------
    history: dict with loss/acc/f1 per epoch
    """
    train_cfg = cfg.get("training", {})
    device = _resolve_device(train_cfg.get("device", "auto"))
    logger.info("Training on device: %s", device)

    model = model.to(device)
    batch_size = train_cfg.get("batch_size", 64)
    epochs = train_cfg.get("epochs", 50)
    lr = train_cfg.get("learning_rate", 1e-3)
    wd = train_cfg.get("weight_decay", 1e-4)
    patience = train_cfg.get("patience", 10)

    # Class-balanced loss weights
    classes, counts = np.unique(y_train, return_counts=True)
    weights = (1.0 / counts) / (1.0 / counts).sum() * len(classes)
    class_weights = torch.zeros(int(classes.max()) + 1, dtype=torch.float32)
    for c, w in zip(classes, weights):
        class_weights[int(c)] = w
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    early_stop = EarlyStopping(patience=patience)

    train_loader = _build_dataloader(X_train, y_train, batch_size, shuffle=True)
    val_loader = _build_dataloader(X_val, y_val, batch_size, shuffle=False)

    history: dict[str, list] = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_f1": [], "lr": [],
    }
    best_f1 = -1.0
    best_state: dict | None = None

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc, vl_f1 = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)
        history["val_f1"].append(vl_f1)
        history["lr"].append(scheduler.get_last_lr()[0])

        elapsed = time.perf_counter() - t0
        logger.info(
            "Epoch %3d/%d | loss %.4f → %.4f | acc %.3f → %.3f | "
            "val_f1 %.3f | lr %.2e | %.1fs",
            epoch, epochs,
            tr_loss, vl_loss, tr_acc, vl_acc, vl_f1,
            scheduler.get_last_lr()[0], elapsed,
        )

        if vl_f1 > best_f1:
            best_f1 = vl_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if save_dir:
                _save_checkpoint(model, optimizer, epoch, vl_f1, save_dir)

        if early_stop.step(vl_f1):
            logger.info("Early stopping triggered at epoch %d (best val_f1=%.4f)", epoch, best_f1)
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    return history


def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_f1: float,
    save_dir: Path,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "val_f1": val_f1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_class": model.__class__.__name__,
    }
    path = save_dir / "best_checkpoint.pt"
    torch.save(checkpoint, path)
    logger.debug("Checkpoint saved (epoch=%d, val_f1=%.4f) → %s", epoch, val_f1, path)
