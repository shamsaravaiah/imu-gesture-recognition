"""UCI HAR dataset loader (used for cross-dataset generalization benchmarking).

Dataset: 30 subjects, 50 Hz, 6 pre-processed inertial axes.
Activities: 1=WALKING, 2=WALKING_UPSTAIRS, 3=WALKING_DOWNSTAIRS,
            4=SITTING, 5=STANDING, 6=LAYING.
Reference: Anguita et al., ESANN 2013.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from safemotion.data.loaders.base import BaseLoader

logger = logging.getLogger(__name__)

# Map UCI-HAR 6-class labels to SafeMotion 3-class risk
_RISK_MAP: dict[int, int] = {
    1: 0,   # walking    → normal
    2: 1,   # upstairs   → high_risk (balance + load)
    3: 1,   # downstairs → high_risk
    4: 0,   # sitting    → normal
    5: 0,   # standing   → normal
    6: 0,   # laying     → normal
}

_INERTIAL_SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]


class UCIHARLoader(BaseLoader):
    """Load raw inertial signals from UCI HAR for cross-dataset tests."""

    def sampling_rate(self) -> int:
        return 50

    def load(self) -> pd.DataFrame:
        """Load train + test splits and return one combined DataFrame."""
        frames = []
        for split in ("train", "test"):
            df = self._load_split(split)
            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)
        self._log_shape(combined, "UCI-HAR")
        return combined

    def _load_split(self, split: str) -> pd.DataFrame:
        split_dir = self.root / split
        inertial_dir = split_dir / "Inertial Signals"

        y = pd.read_csv(
            split_dir / f"y_{split}.txt", header=None, names=["activity_id"]
        )["activity_id"].to_numpy()

        subjects = pd.read_csv(
            split_dir / f"subject_{split}.txt", header=None, names=["subject_id"]
        )["subject_id"].to_numpy()

        # Each row is a 128-sample window — we flatten to individual rows
        # and assign a window_id so downstream can re-window consistently
        signal_arrays: list[np.ndarray] = []
        for sig in _INERTIAL_SIGNALS:
            sig_file = inertial_dir / f"{sig}_{split}.txt"
            arr = pd.read_csv(sig_file, sep=r"\s+", header=None).to_numpy()
            signal_arrays.append(arr)  # shape: (n_windows, 128)

        n_windows, window_len = signal_arrays[0].shape
        rows = []
        for win_idx in range(n_windows):
            activity = int(y[win_idx])
            subject = int(subjects[win_idx])
            risk = _RISK_MAP.get(activity, 0)
            for t in range(window_len):
                row: dict = {
                    "subject_id": subject,
                    "activity_id": activity,
                    "risk_label": risk,
                    "window_id": win_idx,
                    "timestamp_s": t / self.sampling_rate(),
                }
                for sig_name, arr in zip(_INERTIAL_SIGNALS, signal_arrays):
                    row[sig_name] = float(arr[win_idx, t])
                rows.append(row)

        return pd.DataFrame(rows)
