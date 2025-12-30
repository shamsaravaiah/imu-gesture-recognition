"""Unit tests for feature extraction modules."""

import numpy as np
import pytest

from safemotion.features.frequency_domain import extract_frequency_features
from safemotion.features.time_domain import extract_time_features
from safemotion.features.pipeline import extract_features
from safemotion.data.windowing import Window


@pytest.fixture
def synthetic_window() -> np.ndarray:
    """100-sample, 6-channel synthetic IMU window."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((100, 6)).astype(np.float32)


def test_time_features_shape(synthetic_window):
    feat = extract_time_features(synthetic_window)
    assert feat.ndim == 1
    assert len(feat) > 0
    assert np.isfinite(feat).all(), "Time features contain NaN/Inf"


def test_frequency_features_shape(synthetic_window):
    feat = extract_frequency_features(synthetic_window, fs_hz=50.0)
    assert feat.ndim == 1
    assert len(feat) > 0
    assert np.isfinite(feat).all(), "Frequency features contain NaN/Inf"


def test_combined_features(synthetic_window):
    td = extract_time_features(synthetic_window)
    fd = extract_frequency_features(synthetic_window, fs_hz=50.0)
    combined = np.concatenate([td, fd])
    assert combined.dtype == np.float32
    assert np.isfinite(combined).all()


def test_feature_pipeline_batch(synthetic_window):
    windows = [
        Window(data=synthetic_window, activity_id=1, risk_label=0,
               subject_id=1, start_idx=i)
        for i in range(5)
    ]
    X = extract_features(windows, fs_hz=50.0, n_jobs=1)
    assert X.shape == (5, X.shape[1])
    assert np.isfinite(X).all()


def test_zero_signal_tolerance():
    """Feature extractor should not crash on constant-zero signal."""
    zero = np.zeros((100, 6), dtype=np.float32)
    td = extract_time_features(zero)
    fd = extract_frequency_features(zero, fs_hz=50.0)
    assert np.isfinite(td).all()
    assert np.isfinite(fd).all()
