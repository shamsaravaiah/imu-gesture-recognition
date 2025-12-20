"""Abstract base class for all dataset loaders."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class BaseLoader(ABC):
    """Contract that every dataset loader must fulfil.

    Every ``load()`` call returns a ``pd.DataFrame`` with at minimum:

    - ``subject_id``   — integer subject identifier
    - ``activity_id``  — integer activity label
    - ``risk_label``   — int in {0=normal, 1=high_risk, 2=fall}
    - ``timestamp_s``  — float, seconds since start of recording
    - one column per sensor channel (named consistently)
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Return the full dataset as a tidy DataFrame."""
        ...

    @abstractmethod
    def sampling_rate(self) -> int:
        """Return the native sampling rate in Hz."""
        ...

    def _log_shape(self, df: pd.DataFrame, name: str) -> None:
        logger.info(
            "%s loaded — samples=%d, subjects=%d, activities=%s",
            name,
            len(df),
            df["subject_id"].nunique(),
            sorted(df["activity_id"].unique().tolist()),
        )
