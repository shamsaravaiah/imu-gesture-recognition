"""PAMAP2 Physical Activity Monitoring dataset loader.

Dataset: 9 subjects, 3 IMUs (hand / chest / ankle), heart rate, 100 Hz.
Reference: Reiss & Stricker, ISWC 2012.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from safemotion.data.loaders.base import BaseLoader

logger = logging.getLogger(__name__)

# ── Column layout ──────────────────────────────────────────────────────────
# 0: timestamp(s), 1: activityID, 2: heart_rate
# For each of 3 IMUs (hand=cols 3-19, chest=20-36, ankle=37-53):
#   [temp, acc16_x, acc16_y, acc16_z, acc6_x, acc6_y, acc6_z,
#    gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z, ori_w, ori_x, ori_y, ori_z]

_IMU_CHANNELS = [
    "temp",
    "acc16_x", "acc16_y", "acc16_z",
    "acc6_x",  "acc6_y",  "acc6_z",
    "gyro_x",  "gyro_y",  "gyro_z",
    "mag_x",   "mag_y",   "mag_z",
    "ori_w",   "ori_x",   "ori_y",   "ori_z",
]

_LOCATIONS = ["hand", "chest", "ankle"]

_ALL_COLUMNS = (
    ["timestamp_s", "activity_id", "heart_rate"]
    + [f"{loc}_{ch}" for loc in _LOCATIONS for ch in _IMU_CHANNELS]
)

# Mapping PAMAP2 activity IDs → SafeMotion risk labels
# 0 = normal, 1 = high_risk, 2 = fall (PAMAP2 has no fall data)
_ACTIVITY_RISK_MAP: dict[int, int] = {
    1:  0,   # lying
    2:  0,   # sitting
    3:  0,   # standing
    4:  0,   # walking
    5:  0,   # running
    6:  0,   # cycling
    7:  0,   # Nordic walking
    9:  0,   # watching TV
    10: 0,   # computer work
    11: 0,   # car driving
    12: 1,   # ascending stairs  → high_risk (load + balance)
    13: 1,   # descending stairs → high_risk
    16: 0,   # vacuum cleaning
    17: 0,   # ironing
    24: 1,   # rope jumping      → high_risk (high-impact)
}

_KEEP_ACTIVITIES: set[int] = set(_ACTIVITY_RISK_MAP.keys())


class PAMAP2Loader(BaseLoader):
    """Load PAMAP2 Protocol files into a unified DataFrame."""

    def __init__(self, root: Path | str) -> None:
        super().__init__(root)
        self._protocol_dir = self.root

    def sampling_rate(self) -> int:
        return 100

    def load(self) -> pd.DataFrame:
        """Parse all subject*.dat files and return a single DataFrame."""
        files = sorted(self._protocol_dir.glob("subject*.dat"))
        if not files:
            raise FileNotFoundError(
                f"No subject*.dat files found in {self._protocol_dir}"
            )

        frames: list[pd.DataFrame] = []
        for f in files:
            subject_id = int(f.stem.replace("subject", ""))
            df = self._parse_file(f, subject_id)
            frames.append(df)
            logger.debug("Parsed %s → %d rows", f.name, len(df))

        combined = pd.concat(frames, ignore_index=True)
        self._log_shape(combined, "PAMAP2")
        return combined

    def _parse_file(self, path: Path, subject_id: int) -> pd.DataFrame:
        df = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=_ALL_COLUMNS,
            na_values=["NaN"],
        )

        # Drop undefined activity 0 and activities outside our keep-set
        df = df[df["activity_id"].isin(_KEEP_ACTIVITIES)].copy()

        # Map to 3-class risk label
        df["risk_label"] = df["activity_id"].map(_ACTIVITY_RISK_MAP).astype(np.int8)
        df["subject_id"] = np.int8(subject_id)

        # Use only the primary (higher-range) accelerometer and gyroscope
        # from each IMU location; drop orientation quaternions and mag
        cols_to_keep = (
            ["timestamp_s", "subject_id", "activity_id", "risk_label", "heart_rate"]
            + [f"{loc}_{ax}" for loc in _LOCATIONS for ax in
               ["acc16_x", "acc16_y", "acc16_z", "gyro_x", "gyro_y", "gyro_z"]]
        )
        return df[cols_to_keep].reset_index(drop=True)
