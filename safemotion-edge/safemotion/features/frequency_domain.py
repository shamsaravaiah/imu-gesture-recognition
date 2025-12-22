"""Frequency-domain feature extraction for IMU windows.

Uses real-FFT over each channel independently.  All functions accept
a 2-D array of shape (window_len, n_channels).
"""

from __future__ import annotations

import numpy as np


def _rfft_magnitude(x: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (freqs, magnitude_spectrum) for each channel.

    Returns
    -------
    freqs: (n_freqs,) Hz
    mag:   (n_freqs, n_channels) power spectrum (|FFT|²)
    """
    n = x.shape[0]
    window = np.hanning(n)
    windowed = x * window[:, None]
    fft_vals = np.fft.rfft(windowed, axis=0)
    mag = (np.abs(fft_vals) ** 2) / n
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    return freqs, mag


def spectral_energy(x: np.ndarray, fs_hz: float) -> np.ndarray:
    """Total spectral energy per channel."""
    _, mag = _rfft_magnitude(x, fs_hz)
    return mag.sum(axis=0)


def dominant_frequency(x: np.ndarray, fs_hz: float) -> np.ndarray:
    """Frequency of the dominant (max-energy) component per channel."""
    freqs, mag = _rfft_magnitude(x, fs_hz)
    idx = mag.argmax(axis=0)
    return freqs[idx]


def spectral_entropy(x: np.ndarray, fs_hz: float) -> np.ndarray:
    """Normalised spectral entropy per channel."""
    _, mag = _rfft_magnitude(x, fs_hz)
    total = mag.sum(axis=0) + 1e-12
    prob = mag / total
    prob = np.clip(prob, 1e-12, 1.0)
    ent = -(prob * np.log2(prob)).sum(axis=0)
    max_ent = np.log2(mag.shape[0] + 1e-12)
    return ent / max_ent


def spectral_centroid(x: np.ndarray, fs_hz: float) -> np.ndarray:
    """Weighted mean frequency per channel."""
    freqs, mag = _rfft_magnitude(x, fs_hz)
    total = mag.sum(axis=0) + 1e-12
    return (freqs[:, None] * mag).sum(axis=0) / total


def spectral_rolloff(
    x: np.ndarray,
    fs_hz: float,
    threshold: float = 0.85,
) -> np.ndarray:
    """Frequency below which `threshold` fraction of energy lies."""
    freqs, mag = _rfft_magnitude(x, fs_hz)
    cumsum = np.cumsum(mag, axis=0)
    total = cumsum[-1] + 1e-12
    rolloff_idx = np.argmax(cumsum >= threshold * total, axis=0)
    return freqs[rolloff_idx]


def band_power(
    x: np.ndarray,
    fs_hz: float,
    f_low: float,
    f_high: float,
) -> np.ndarray:
    """Fraction of total power in frequency band [f_low, f_high) per channel."""
    freqs, mag = _rfft_magnitude(x, fs_hz)
    mask = (freqs >= f_low) & (freqs < f_high)
    band = mag[mask].sum(axis=0)
    total = mag.sum(axis=0) + 1e-12
    return band / total


# ── Standard band boundaries (Hz) ────────────────────────────────────────
_BANDS = [
    ("0_2hz",   0.0,  2.0),
    ("2_5hz",   2.0,  5.0),
    ("5_10hz",  5.0,  10.0),
    ("10_25hz", 10.0, 25.0),
]


def extract_frequency_features(x: np.ndarray, fs_hz: float = 50.0) -> np.ndarray:
    """Compute all frequency-domain features and return a flat vector."""
    parts: list[np.ndarray] = [
        spectral_energy(x, fs_hz).flatten(),
        dominant_frequency(x, fs_hz).flatten(),
        spectral_entropy(x, fs_hz).flatten(),
        spectral_centroid(x, fs_hz).flatten(),
        spectral_rolloff(x, fs_hz).flatten(),
    ]
    for _, f_lo, f_hi in _BANDS:
        parts.append(band_power(x, fs_hz, f_lo, f_hi).flatten())

    vec = np.concatenate(parts).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
