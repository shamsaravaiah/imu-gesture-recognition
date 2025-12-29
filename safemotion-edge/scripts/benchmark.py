"""Run edge inference benchmark and save results to artifacts/reports/benchmark.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from safemotion.inference.benchmark import run_full_benchmark, print_benchmark_table
from safemotion.models import build_tcn
from safemotion.utils.config import load_config
from safemotion.utils.logging import setup_logging
import logging
import torch


def main() -> None:
    setup_logging(logging.INFO)
    cfg = load_config()

    onnx_dir = ROOT / "artifacts" / "onnx"
    reports_dir = ROOT / "artifacts" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = onnx_dir / "tcn_fp32.onnx"
    int8_path = onnx_dir / "tcn_quantized.onnx"

    if not fp32_path.exists() or not int8_path.exists():
        print("ONNX models not found. Run train_all.py first.")
        return

    model = build_tcn(cfg)
    ckpt_path = ROOT / "artifacts" / "models" / "tcn_final.pt"
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))

    input_shape = tuple(cfg["inference"]["benchmark"]["input_shape"])
    results = run_full_benchmark(model, fp32_path, int8_path, input_shape, cfg)

    out_path = reports_dir / "benchmark.json"
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"Benchmark saved → {out_path}")


if __name__ == "__main__":
    main()
