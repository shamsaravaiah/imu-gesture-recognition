"""Signal preprocessing: resampling, filtering, normalisation.

Each function operates on a single subject/trial DataFrame and returns
a cleaned DataFrame at the target sampling rate.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample_poly
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)

ScalerType = Literal["standard", "minmax", "robust"]


def interpolate_missing(df: pd.DataFrame, sensor_cols: list[str]) -> pd.DataFrame:
    """Linear interpolation of NaN values in sensor columns."""
    df = df.copy()
    df[sensor_cols] = df[sensor_cols].interpolate(method="linear", limit_direction="both")
    return df


def butterworth_lowpass(
    signal: np.ndarray,
    cutoff_hz: float,
    fs_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass filter."""
    nyq = 0.5 * fs_hz
    wn = min(cutoff_hz / nyq, 0.99)  # clamp to valid range
    b, a = butter(order, wn, btype="low", analog=False)
    return filtfilt(b, a, signal, axis=0)


def separate_gravity(
    acc: np.ndarray,
    fs_hz: float,
    cutoff_hz: float = 0.3,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate accelerometer signal into body acceleration and gravity.

    Returns
    -------
    body_acc: high-frequency component (motion)
    gravity:  low-frequency component (≤cutoff_hz)
    """
    gravity = butterworth_lowpass(acc, cutoff_hz, fs_hz, order)
    body_acc = acc - gravity
    return body_acc, gravity


def resample_signal(
    df: pd.DataFrame,
    sensor_cols: list[str],
    src_hz: int,
    tgt_hz: int,
) -> pd.DataFrame:
    """Resample all sensor columns from src_hz to tgt_hz using polyphase filter."""
    if src_hz == tgt_hz:
        return df.copy()

    from math import gcd

    g = gcd(src_hz, tgt_hz)
    up, down = tgt_hz // g, src_hz // g

    resampled: dict[str, np.ndarray] = {}
    for col in sensor_cols:
        resampled[col] = resample_poly(df[col].to_numpy(), up, down)

    n_out = len(next(iter(resampled.values())))
    out = pd.DataFrame(resampled)
    out["timestamp_s"] = np.arange(n_out) / tgt_hz

    # Carry forward scalar metadata columns (take first value per window)
    for col in df.columns:
        if col not in sensor_cols and col != "timestamp_s":
            out[col] = df[col].iloc[0]

    return out[df.columns].reset_index(drop=True)


def build_scaler(scaler_type: ScalerType = "standard"):
    """Return an unfitted sklearn scaler."""
    mapping = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }
    cls = mapping.get(scaler_type, StandardScaler)
    return cls()
