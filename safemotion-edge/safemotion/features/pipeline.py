"""Feature extraction pipeline.

Combines time-domain and frequency-domain features from windowed IMU data,
handles scaling, and serialises the fitted scaler for inference.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from safemotion.data.windowing import Window
from safemotion.features.frequency_domain import extract_frequency_features
from safemotion.features.time_domain import extract_time_features

logger = logging.getLogger(__name__)


def _extract_one(window: Window, fs_hz: float) -> np.ndarray:
    """Extract combined feature vector from a single window."""
    td = extract_time_features(window.data)
    fd = extract_frequency_features(window.data, fs_hz=fs_hz)
    return np.concatenate([td, fd])


def extract_features(
    windows: list[Window],
    fs_hz: float = 50.0,
    n_jobs: int = -1,
) -> np.ndarray:
    """Extract features from all windows in parallel.

    Parameters
    ----------
    windows: list of Window objects
    fs_hz: sampling rate (post-resampling)
    n_jobs: parallel workers (-1 = all CPUs)

    Returns
    -------
    X: (n_windows, n_features) float32
    """
    logger.info("Extracting features from %d windows (fs=%dHz) ...", len(windows), fs_hz)

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_extract_one)(w, fs_hz)
        for w in tqdm(windows, desc="Feature extraction", unit="win")
    )
    X = np.stack(results, axis=0).astype(np.float32)
    logger.info("Feature matrix shape: %s", X.shape)
    return X


def get_feature_names(
    n_channels: int,
    fs_hz: float = 50.0,
    channel_names: list[str] | None = None,
) -> list[str]:
    """Generate human-readable feature names for the feature matrix.

    Used in model explainability reports.
    """
    if channel_names is None:
        channel_names = [f"ch{i}" for i in range(n_channels)]

    td_stats = [
        "mean", "std", "min", "max", "range", "rms",
        "skewness", "kurtosis", "zcr", "sma", "mad", "iqr",
    ]
    names: list[str] = []

    # Per-channel time-domain stats
    for stat in td_stats:
        for ch in channel_names:
            names.append(f"{ch}_{stat}")

    # Pairwise correlations
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            names.append(f"corr_{channel_names[i]}_{channel_names[j]}")

    # Magnitude features (per group of 3)
    for start in range(0, n_channels - 2, 3):
        grp = channel_names[start : start + 3]
        grp_name = "_".join(grp)
        for stat in ["mag_mean", "mag_std", "mag_max"]:
            names.append(f"{grp_name}_{stat}")

    # Frequency-domain per channel
    fd_stats = [
        "spectral_energy", "dominant_freq", "spectral_entropy",
        "spectral_centroid", "spectral_rolloff",
        "bp_0_2hz", "bp_2_5hz", "bp_5_10hz", "bp_10_25hz",
    ]
    for stat in fd_stats:
        for ch in channel_names:
            names.append(f"{ch}_{stat}")

    return names


def save_scaler(scaler, path: Path | str) -> None:
    """Serialise a fitted sklearn scaler to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(scaler, fh)
    logger.info("Scaler saved to %s", path)


def load_scaler(path: Path | str):
    """Load a previously saved scaler."""
    with open(Path(path), "rb") as fh:
        scaler = pickle.load(fh)
    return scaler
