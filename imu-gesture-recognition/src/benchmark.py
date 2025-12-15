import argparse
import json
import time
from pathlib import Path
from typing import Dict

import matplotlib
import numpy as np
import seaborn as sns
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark TFLite inference latency.")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="Directory with processed arrays.")
    parser.add_argument("--models_dir", type=str, default="models", help="Directory with TFLite models.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory for benchmark plots.")
    parser.add_argument("--num_runs", type=int, default=500, help="Inference passes per model.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def _single_inference_latency(interpreter, input_details, output_details, sample: np.ndarray) -> float:
    input_data = sample[np.newaxis, ...]
    if input_details["dtype"] == np.int8:
        scale, zero = input_details["quantization"]
        input_data = np.round(input_data / scale + zero).astype(np.int8)
    else:
        input_data = input_data.astype(np.float32)

    t0 = time.perf_counter()
    interpreter.set_tensor(input_details["index"], input_data)
    interpreter.invoke()
    _ = interpreter.get_tensor(output_details["index"])
    return (time.perf_counter() - t0) * 1000.0


def benchmark_model(model_path: Path, X_test: np.ndarray, num_runs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    indices = rng.integers(low=0, high=len(X_test), size=num_runs)
    latencies = [
        _single_inference_latency(interpreter, input_details, output_details, X_test[idx])
        for idx in indices
    ]
    return np.array(latencies, dtype=np.float32)


def summarize_latencies(latencies: np.ndarray) -> Dict[str, float]:
    return {
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
    }


def plot_violin(float_lat: np.ndarray, int8_lat: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    sns.violinplot(data=[float_lat, int8_lat], inner="quartile")
    plt.xticks([0, 1], ["TFLite Float", "TFLite INT8"])
    plt.ylabel("Latency (ms)")
    plt.title("Inference Latency Distribution (500 passes)")
    plt.axhline(30.0, color="red", linestyle="--", linewidth=1.5, label="30ms target")

    float_mean = float(np.mean(float_lat))
    int8_mean = float(np.mean(int8_lat))
    plt.text(0, float_mean + 0.2, f"Mean: {float_mean:.3f} ms", ha="center")
    plt.text(1, int8_mean + 0.2, f"Mean: {int8_mean:.3f} ms", ha="center")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    X_test = np.load(data_dir / "X_test.npy")
    float_path = models_dir / "gesture_model.tflite"
    int8_path = models_dir / "gesture_model_int8.tflite"

    float_lat = benchmark_model(float_path, X_test, args.num_runs, args.seed)
    int8_lat = benchmark_model(int8_path, X_test, args.num_runs, args.seed + 1)

    float_stats = summarize_latencies(float_lat)
    int8_stats = summarize_latencies(int8_lat)

    print("TFLite Float latency stats (ms):")
    print(json.dumps(float_stats, indent=2))
    print("TFLite INT8 latency stats (ms):")
    print(json.dumps(int8_stats, indent=2))

    if int8_stats["mean_ms"] >= 30.0:
        print("Warning: INT8 mean latency is above 30ms target in this environment.")
    else:
        print("INT8 mean latency meets sub-30ms target.")

    out_plot = results_dir / "latency_benchmark.png"
    plot_violin(float_lat, int8_lat, out_plot)
    print(f"Saved latency benchmark plot to {out_plot}")


if __name__ == "__main__":
    main()
