import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AXES = ["ax", "ay", "az", "gx", "gy", "gz"]
GESTURES = ["PUNCH", "CIRCLE", "SWIPE_LEFT", "SWIPE_RIGHT", "SHAKE"]


def _base_noise(window_size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, 0.02, size=(window_size, 6))


def _gesture_waveform(gesture: str, window_size: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, 1.0, window_size, endpoint=False)
    signal = _base_noise(window_size, rng)

    if gesture == "PUNCH":
        spike_center = rng.integers(low=10, high=22)
        spike = np.exp(-0.5 * ((np.arange(window_size) - spike_center) / 1.8) ** 2)
        signal[:, 0] += 2.8 * spike
        signal[:, 3] += 0.3 * spike
    elif gesture == "CIRCLE":
        signal[:, 1] += 1.2 * np.sin(2 * np.pi * 2.0 * t)
        signal[:, 2] += 1.1 * np.cos(2 * np.pi * 2.0 * t)
        signal[:, 5] += 1.0 * np.sin(2 * np.pi * 2.0 * t + np.pi / 4)
    elif gesture == "SWIPE_LEFT":
        signal[:, 1] += np.linspace(0.2, -1.6, window_size)
        signal[:, 2] += 0.25 * np.sin(2 * np.pi * t)
        signal[:, 4] += -0.25 * np.linspace(0.0, 1.0, window_size)
    elif gesture == "SWIPE_RIGHT":
        signal[:, 1] += np.linspace(-0.2, 1.6, window_size)
        signal[:, 2] += 0.25 * np.sin(2 * np.pi * t + np.pi)
        signal[:, 4] += 0.25 * np.linspace(0.0, 1.0, window_size)
    elif gesture == "SHAKE":
        for axis in range(6):
            freq = rng.uniform(8.0, 14.0)
            phase = rng.uniform(0.0, 2 * np.pi)
            signal[:, axis] += 0.8 * np.sin(2 * np.pi * freq * t + phase)
        signal += rng.normal(0.0, 0.12, size=(window_size, 6))
    else:
        raise ValueError(f"Unknown gesture: {gesture}")

    return signal


def generate_gesture_samples(
    gesture: str,
    n_samples: int,
    window_size: int,
    noise_std: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    for _ in range(n_samples):
        signal = _gesture_waveform(gesture, window_size, rng)
        amplitude_scale = rng.uniform(0.85, 1.15)
        signal *= amplitude_scale
        signal += rng.normal(0.0, noise_std, size=signal.shape)

        sample_df = pd.DataFrame(signal, columns=AXES)
        sample_df["label"] = gesture
        rows.append(sample_df)

    return pd.concat(rows, ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate 6-DOF IMU gesture data.")
    parser.add_argument("--output_dir", type=str, default="data/raw", help="Output directory for CSV files.")
    parser.add_argument("--samples_per_class", type=int, default=200, help="Number of gesture samples per class.")
    parser.add_argument("--window_size", type=int, default=50, help="Timesteps per gesture sample.")
    parser.add_argument("--noise_std", type=float, default=0.05, help="Gaussian noise std for augmentation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    print("Generating synthetic IMU data...")

    for gesture in GESTURES:
        df = generate_gesture_samples(
            gesture=gesture,
            n_samples=args.samples_per_class,
            window_size=args.window_size,
            noise_std=args.noise_std,
            rng=rng,
        )
        out_path = output_dir / f"{gesture.lower()}.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {gesture:<12} -> {out_path} ({len(df)} rows)")

    print("Done.")


if __name__ == "__main__":
    main()
