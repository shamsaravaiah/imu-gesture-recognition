"""Time-domain feature extraction for IMU windows.

All functions accept a 2-D array of shape (window_len, n_channels)
and return a 1-D feature vector.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew


def mean(x: np.ndarray) -> np.ndarray:
    return np.mean(x, axis=0)


def std(x: np.ndarray) -> np.ndarray:
    return np.std(x, axis=0, ddof=1)


def minimum(x: np.ndarray) -> np.ndarray:
    return np.min(x, axis=0)


def maximum(x: np.ndarray) -> np.ndarray:
    return np.max(x, axis=0)


def signal_range(x: np.ndarray) -> np.ndarray:
    return np.ptp(x, axis=0)


def rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x**2, axis=0))


def skewness(x: np.ndarray) -> np.ndarray:
    return skew(x, axis=0)


def kurtosis_feat(x: np.ndarray) -> np.ndarray:
    return kurtosis(x, axis=0)


def zero_crossing_rate(x: np.ndarray) -> np.ndarray:
    """Fraction of samples where the signal crosses zero."""
    signs = np.sign(x)
    crossings = np.diff(signs, axis=0) != 0
    return crossings.mean(axis=0)


def signal_magnitude_area(x: np.ndarray) -> np.ndarray:
    """SMA — area under |signal| normalised by window length."""
    return np.mean(np.abs(x), axis=0)


def mean_absolute_deviation(x: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(x - x.mean(axis=0)), axis=0)


def interquartile_range(x: np.ndarray) -> np.ndarray:
    return np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0)


def pairwise_correlation(x: np.ndarray) -> np.ndarray:
    """Return upper-triangle Pearson correlations between channels."""
    n_ch = x.shape[1]
    corrs = []
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            c = np.corrcoef(x[:, i], x[:, j])[0, 1]
            corrs.append(0.0 if np.isnan(c) else c)
    return np.array(corrs, dtype=np.float32)


def magnitude(x: np.ndarray) -> np.ndarray:
    """Euclidean magnitude of each multi-axis group (every 3 columns)."""
    n_ch = x.shape[1]
    mags = []
    for start in range(0, n_ch - 2, 3):
        chunk = x[:, start : start + 3]
        mag = np.sqrt((chunk**2).sum(axis=1))
        mags.extend([np.mean(mag), np.std(mag), np.max(mag)])
    return np.array(mags, dtype=np.float32)


# ── Registry ──────────────────────────────────────────────────────────────

_TIME_FEATURES = [
    ("mean",     mean),
    ("std",      std),
    ("min",      minimum),
    ("max",      maximum),
    ("range",    signal_range),
    ("rms",      rms),
    ("skewness", skewness),
    ("kurtosis", kurtosis_feat),
    ("zcr",      zero_crossing_rate),
    ("sma",      signal_magnitude_area),
    ("mad",      mean_absolute_deviation),
    ("iqr",      interquartile_range),
]


def extract_time_features(x: np.ndarray) -> np.ndarray:
    """Compute all registered time-domain features and return flat vector."""
    parts: list[np.ndarray] = []
    for _, fn in _TIME_FEATURES:
        parts.append(fn(x).flatten())

    # Cross-channel correlations and magnitude features
    parts.append(pairwise_correlation(x))
    parts.append(magnitude(x))

    vec = np.concatenate(parts).astype(np.float32)
    # Replace any remaining NaN/Inf with 0
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec
