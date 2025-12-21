"""Sliding-window segmentation for time-series sensor data.

Produces fixed-length windows with configurable overlap.
Each window carries a single majority-vote label, subject_id, and
metadata for leave-one-subject-out validation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Window:
    """A single segmented window of sensor data."""

    data: np.ndarray          # shape: (window_len, n_channels)
    activity_id: int
    risk_label: int           # 0=normal, 1=high_risk, 2=fall
    subject_id: int
    start_idx: int
    channel_names: list[str] = field(default_factory=list)


def sliding_windows(
    df: pd.DataFrame,
    sensor_cols: list[str],
    window_size: int,
    step_size: int,
    label_col: str = "risk_label",
    activity_col: str = "activity_id",
    subject_col: str = "subject_id",
    min_valid_ratio: float = 0.8,
) -> Iterator[Window]:
    """Yield ``Window`` objects via sliding-window segmentation.

    Parameters
    ----------
    df:
        Input DataFrame (single subject/recording recommended).
    sensor_cols:
        Columns to include in the window data array.
    window_size:
        Number of samples per window.
    step_size:
        Samples to advance between consecutive windows (controls overlap).
    label_col:
        Column to use for majority-vote labelling.
    min_valid_ratio:
        Minimum fraction of non-NaN rows required to emit a window.
    """
    data = df[sensor_cols].to_numpy(dtype=np.float32)
    labels = df[label_col].to_numpy()
    activities = df[activity_col].to_numpy()
    subjects = df[subject_col].to_numpy()

    n_samples = len(data)
    for start in range(0, n_samples - window_size + 1, step_size):
        end = start + window_size
        chunk = data[start:end]

        # Drop windows with too many NaNs
        valid_ratio = np.isfinite(chunk).all(axis=1).mean()
        if valid_ratio < min_valid_ratio:
            continue

        # Majority-vote label
        win_labels = labels[start:end]
        majority_risk = int(np.bincount(win_labels.astype(int)).argmax())
        majority_activity = int(np.bincount(activities[start:end].astype(int)).argmax())
        subject_id = int(subjects[start])

        yield Window(
            data=chunk,
            activity_id=majority_activity,
            risk_label=majority_risk,
            subject_id=subject_id,
            start_idx=start,
            channel_names=sensor_cols,
        )


def windows_to_arrays(
    windows: list[Window],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a list of Window objects to NumPy arrays.

    Returns
    -------
    X:          (n_windows, window_len, n_channels)  float32
    y_risk:     (n_windows,)  int8
    y_activity: (n_windows,)  int16
    subjects:   (n_windows,)  int16
    """
    X = np.stack([w.data for w in windows], axis=0)
    y_risk = np.array([w.risk_label for w in windows], dtype=np.int8)
    y_activity = np.array([w.activity_id for w in windows], dtype=np.int16)
    subjects = np.array([w.subject_id for w in windows], dtype=np.int16)
    return X, y_risk, y_activity, subjects


def compute_window_params(
    window_size_s: float,
    overlap_ratio: float,
    sampling_rate_hz: int,
) -> tuple[int, int]:
    """Compute (window_size, step_size) in samples.

    Parameters
    ----------
    window_size_s: window duration in seconds
    overlap_ratio: fraction of overlap [0, 1)
    sampling_rate_hz: target sampling rate after resampling
    """
    window_size = int(window_size_s * sampling_rate_hz)
    step_size = max(1, int(window_size * (1.0 - overlap_ratio)))
    logger.debug(
        "Window params: %d samples (%.1fs @ %dHz), step=%d (overlap=%.0f%%)",
        window_size,
        window_size_s,
        sampling_rate_hz,
        step_size,
        overlap_ratio * 100,
    )
    return window_size, step_size
