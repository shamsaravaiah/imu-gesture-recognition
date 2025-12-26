"""Edge inference benchmarking.

Measures latency, throughput, and memory footprint for ONNX models — the
exact profiling methodology used when deploying to NXP/Qualcomm-class hardware.

Outputs a benchmark table comparing:
  - FP32 PyTorch (development baseline)
  - FP32 ONNX Runtime
  - INT8 ONNX Runtime (quantized)

This table belongs in the project README and in any technical presentation.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _warmup_and_time(
    run_fn,
    n_warmup: int = 10,
    n_timing: int = 100,
) -> dict[str, float]:
    """Run `run_fn` repeatedly and return latency statistics (ms)."""
    for _ in range(n_warmup):
        run_fn()

    times_ms: list[float] = []
    for _ in range(n_timing):
        t0 = time.perf_counter()
        run_fn()
        times_ms.append((time.perf_counter() - t0) * 1e3)

    return {
        "mean_ms": float(np.mean(times_ms)),
        "std_ms": float(np.std(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
        "min_ms": float(np.min(times_ms)),
        "max_ms": float(np.max(times_ms)),
    }


def benchmark_pytorch(
    model,
    input_shape: tuple[int, ...] = (1, 100, 6),
    n_warmup: int = 10,
    n_timing: int = 100,
    device: str = "cpu",
) -> dict[str, Any]:
    """Benchmark a PyTorch model on a single window (edge scenario)."""
    import torch

    model = model.to(device).eval()
    dummy = torch.randn(*input_shape, dtype=torch.float32, device=device)

    def run():
        with torch.no_grad():
            model(dummy)

    stats = _warmup_and_time(run, n_warmup, n_timing)

    param_count = sum(p.numel() for p in model.parameters())
    param_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    return {
        "backend": f"PyTorch-{device}",
        "param_count": param_count,
        "model_size_mb": round(param_mb, 3),
        **stats,
    }


def benchmark_onnx(
    onnx_path: Path | str,
    input_shape: tuple[int, ...] = (1, 100, 6),
    n_warmup: int = 10,
    n_timing: int = 100,
    label: str | None = None,
) -> dict[str, Any]:
    """Benchmark an ONNX model with ONNX Runtime (CPU EP)."""
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1   # single-threaded = realistic MCU scenario
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts)

    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(*input_shape).astype(np.float32)

    def run():
        sess.run(None, {input_name: dummy})

    stats = _warmup_and_time(run, n_warmup, n_timing)
    size_mb = onnx_path.stat().st_size / 1e6

    return {
        "backend": label or f"ONNX-{onnx_path.name}",
        "model_size_mb": round(size_mb, 3),
        **stats,
    }


def print_benchmark_table(results: list[dict[str, Any]]) -> None:
    """Pretty-print a benchmark comparison table."""
    header = f"{'Backend':<30} {'Size(MB)':>9} {'Mean(ms)':>9} {'P95(ms)':>9} {'P99(ms)':>9}"
    logger.info("=" * len(header))
    logger.info("Edge Inference Benchmark")
    logger.info("=" * len(header))
    logger.info(header)
    logger.info("-" * len(header))
    for r in results:
        logger.info(
            "%-30s %9.3f %9.2f %9.2f %9.2f",
            r["backend"],
            r.get("model_size_mb", 0),
            r.get("mean_ms", 0),
            r.get("p95_ms", 0),
            r.get("p99_ms", 0),
        )
    logger.info("=" * len(header))


def run_full_benchmark(
    pytorch_model,
    fp32_onnx_path: Path | str,
    int8_onnx_path: Path | str,
    input_shape: tuple[int, ...] = (1, 100, 6),
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run all benchmarks and return a list of result dicts."""
    bench_cfg = (cfg or {}).get("inference", {}).get("benchmark", {})
    n_warmup = bench_cfg.get("warmup_runs", 10)
    n_timing = bench_cfg.get("timing_runs", 100)

    results = [
        benchmark_pytorch(pytorch_model, input_shape, n_warmup, n_timing),
        benchmark_onnx(fp32_onnx_path, input_shape, n_warmup, n_timing, label="ONNX FP32"),
        benchmark_onnx(int8_onnx_path, input_shape, n_warmup, n_timing, label="ONNX INT8"),
    ]
    print_benchmark_table(results)
    return results
