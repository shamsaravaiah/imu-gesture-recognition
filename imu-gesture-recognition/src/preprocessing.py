import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


AXES = ["ax", "ay", "az", "gx", "gy", "gz"]


def load_raw_csvs(raw_dir: Path) -> List[Tuple[str, pd.DataFrame]]:
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    data = []
    for path in files:
        df = pd.read_csv(path)
        missing = [col for col in AXES + ["label"] if col not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        data.append((path.stem, df))
    return data


def create_windows(
    datasets: List[Tuple[str, pd.DataFrame]],
    window: int,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    labels = sorted({df["label"].iloc[0] for _, df in datasets})
    class_to_idx = {label: idx for idx, label in enumerate(labels)}

    windows, y = [], []
    for _, df in datasets:
        values = df[AXES].to_numpy(dtype=np.float32)
        label = df["label"].iloc[0]
        for start in range(0, len(values) - window + 1, stride):
            chunk = values[start : start + window]
            windows.append(chunk)
            y.append(class_to_idx[label])

    return np.asarray(windows, dtype=np.float32), np.asarray(y, dtype=np.int32), class_to_idx


def minmax_scale_to_unit_range(X: np.ndarray) -> Tuple[np.ndarray, Dict[str, List[float]]]:
    axis_min = X.min(axis=(0, 1))
    axis_max = X.max(axis=(0, 1))
    denom = np.where((axis_max - axis_min) == 0, 1.0, axis_max - axis_min)
    X_scaled = 2.0 * (X - axis_min) / denom - 1.0

    scaler = {
        "axes": AXES,
        "min": axis_min.tolist(),
        "max": axis_max.tolist(),
    }
    return X_scaled.astype(np.float32), scaler


def save_arrays(output_dir: Path, X_train, X_val, X_test, y_train, y_val, y_test) -> None:
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "y_test.npy", y_test)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess synthetic IMU data.")
    parser.add_argument("--raw_dir", type=str, default="data/raw", help="Directory with raw CSV files.")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Directory for processed arrays.")
    parser.add_argument("--window", type=int, default=50, help="Sliding window size.")
    parser.add_argument("--stride", type=int, default=25, help="Sliding window stride.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_raw_csvs(raw_dir)
    X, y, class_to_idx = create_windows(datasets, window=args.window, stride=args.stride)
    X, scaler = minmax_scale_to_unit_range(X)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=args.seed,
        stratify=y,
    )
    val_ratio = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_ratio,
        random_state=args.seed,
        stratify=y_train_val,
    )

    save_arrays(output_dir, X_train, X_val, X_test, y_train, y_val, y_test)

    label_map = {
        "class_to_index": class_to_idx,
        "index_to_class": {str(v): k for k, v in class_to_idx.items()},
    }
    with open(output_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
    with open(output_dir / "scaler_params.json", "w", encoding="utf-8") as f:
        json.dump(scaler, f, indent=2)

    print(f"Windows created: {len(X)}")
    print(f"Train/Val/Test shapes: {X_train.shape}, {X_val.shape}, {X_test.shape}")
    print(f"Saved processed artifacts to {output_dir}")


if __name__ == "__main__":
    main()
