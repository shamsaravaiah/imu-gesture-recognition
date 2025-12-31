"""Unit tests for windowing and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from safemotion.data.windowing import (
    compute_window_params,
    sliding_windows,
    windows_to_arrays,
)
from safemotion.data.preprocessing import butterworth_lowpass, separate_gravity


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Synthetic 500-sample, 6-channel DataFrame with labels."""
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({
        "acc_x": rng.standard_normal(n),
        "acc_y": rng.standard_normal(n),
        "acc_z": rng.standard_normal(n),
        "gyro_x": rng.standard_normal(n),
        "gyro_y": rng.standard_normal(n),
        "gyro_z": rng.standard_normal(n),
        "risk_label":  np.random.randint(0, 3, n),
        "activity_id": np.ones(n, dtype=int),
        "subject_id":  np.ones(n, dtype=int),
        "timestamp_s": np.arange(n) / 50.0,
    })
    return df


def test_compute_window_params():
    win_size, step = compute_window_params(2.0, 0.5, 50)
    assert win_size == 100
    assert step == 50


def test_sliding_windows_count(synthetic_df):
    windows = list(
        sliding_windows(
            synthetic_df,
            sensor_cols=["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"],
            window_size=100,
            step_size=50,
        )
    )
    assert len(windows) > 0
    assert windows[0].data.shape == (100, 6)


def test_windows_to_arrays(synthetic_df):
    windows = list(
        sliding_windows(
            synthetic_df,
            sensor_cols=["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"],
            window_size=100,
            step_size=50,
        )
    )
    X, y_risk, y_act, subjects = windows_to_arrays(windows)
    assert X.ndim == 3
    assert X.shape[1] == 100
    assert X.shape[2] == 6
    assert X.dtype == np.float32
    assert len(y_risk) == len(windows)


def test_butterworth_filter():
    fs = 50.0
    t = np.linspace(0, 2, int(2 * fs))
    # Mix of 0.1 Hz (gravity-like) and 5 Hz (body motion)
    sig = np.sin(2 * np.pi * 0.1 * t) + 0.5 * np.sin(2 * np.pi * 5 * t)
    filtered = butterworth_lowpass(sig, cutoff_hz=0.3, fs_hz=fs, order=4)
    # Filtered output should have lower variance than input
    assert filtered.std() < sig.std()


def test_separate_gravity():
    fs = 50.0
    t = np.linspace(0, 2, int(2 * fs))
    sig = np.sin(2 * np.pi * 0.1 * t) + 0.5 * np.sin(2 * np.pi * 5 * t)
    body, gravity = separate_gravity(sig, fs_hz=fs)
    # Gravity component should be smooth (low std body)
    assert gravity.std() < sig.std()
    # Body + gravity should approximately reconstruct original
    assert np.allclose(body + gravity, sig, atol=1e-6)
