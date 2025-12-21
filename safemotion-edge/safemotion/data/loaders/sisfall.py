"""SisFall dataset loader.

Dataset: 38 subjects (19 young SA*, 9 elderly SE*), 200 Hz.
Sensors: ADXL345 (acc±16g), ITG3200 (gyro±2000°/s), MMA8451Q (acc±8g).
Reference: Sucerquia et al., Sensors 2017.

File naming: <CODE>_<SUBJECT>_R<TRIAL>.txt
  Fall codes: F01–F15
  ADL codes:  D01–D19
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from safemotion.data.loaders.base import BaseLoader

logger = logging.getLogger(__name__)

_COLUMNS = [
    "adxl_x", "adxl_y", "adxl_z",   # ADXL345 accel (mg, ±16 g)
    "gyro_x", "gyro_y", "gyro_z",    # ITG3200 gyro (dps, ±2000°/s)
    "mma_x",  "mma_y",  "mma_z",     # MMA8451Q accel (mg, ±8 g)
]

# High-risk ADL codes: stumble, near-falls, rapid bending
_HIGH_RISK_ADL = {"D11", "D15", "D16", "D18"}

# Activity code → integer activity_id
# Falls get IDs 100+ so they don't clash with ADL codes
_FILE_PATTERN = re.compile(r"^([DF]\d+)_(S[AE]\d+)_R(\d+)\.txt$")


def _code_to_activity_id(code: str) -> int:
    prefix = code[0]
    number = int(code[1:])
    return number if prefix == "D" else 100 + number


def _code_to_risk_label(code: str) -> int:
    """Map activity code to 3-class risk label."""
    if code.startswith("F"):
        return 2   # fall
    if code in _HIGH_RISK_ADL:
        return 1   # high_risk
    return 0       # normal


def _subject_to_id(subject_str: str) -> int:
    """SA01 → 1, SE01 → 100+1."""
    kind = subject_str[:2]
    number = int(subject_str[2:])
    return number if kind == "SA" else 100 + number


class SisFallLoader(BaseLoader):
    """Load SisFall into a unified DataFrame."""

    def sampling_rate(self) -> int:
        return 200

    def load(self) -> pd.DataFrame:
        subject_dirs = sorted(
            [d for d in self.root.iterdir() if d.is_dir() and d.name != "__MACOSX"]
        )
        if not subject_dirs:
            raise FileNotFoundError(f"No subject directories found in {self.root}")

        frames: list[pd.DataFrame] = []
        for subj_dir in subject_dirs:
            subject_id = _subject_to_id(subj_dir.name)
            for txt_file in sorted(subj_dir.glob("*.txt")):
                m = _FILE_PATTERN.match(txt_file.name)
                if not m:
                    continue
                code, _, trial = m.group(1), m.group(2), int(m.group(3))
                df = self._parse_file(txt_file, subject_id, code, trial)
                if df is not None:
                    frames.append(df)

        if not frames:
            raise RuntimeError("SisFall: no valid files parsed")

        combined = pd.concat(frames, ignore_index=True)
        self._log_shape(combined, "SisFall")
        return combined

    def _parse_file(
        self,
        path: Path,
        subject_id: int,
        code: str,
        trial: int,
    ) -> pd.DataFrame | None:
        try:
            # Format: comma-separated integers, each row ends with ';'
            text = path.read_text(errors="replace")
            rows = []
            for line in text.splitlines():
                line = line.strip().rstrip(";").strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) != 9:
                    continue
                rows.append([int(p) for p in parts])

            if not rows:
                return None

            df = pd.DataFrame(rows, columns=_COLUMNS)
            df["timestamp_s"] = np.arange(len(df)) / self.sampling_rate()
            df["subject_id"] = np.int16(subject_id)
            df["activity_id"] = np.int16(_code_to_activity_id(code))
            df["risk_label"] = np.int8(_code_to_risk_label(code))
            df["trial"] = np.int8(trial)

            # Convert ADXL345 and MMA8451Q to g (raw counts → g)
            # ADXL345: 1 LSB = 3.9 mg at ±16 g
            df[["adxl_x", "adxl_y", "adxl_z"]] *= 3.9e-3
            # MMA8451Q: 1 LSB ≈ 0.244 mg at ±8 g (14-bit)
            df[["mma_x", "mma_y", "mma_z"]] *= 0.244e-3
            # ITG3200: 1 LSB = 1/14.375 dps
            df[["gyro_x", "gyro_y", "gyro_z"]] /= 14.375

            return df

        except Exception as exc:
            logger.warning("Failed to parse %s: %s", path.name, exc)
            return None
