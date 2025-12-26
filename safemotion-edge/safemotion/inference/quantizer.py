"""Model export and quantization pipeline.

Exports trained PyTorch models to ONNX and applies dynamic INT8 quantization
for edge deployment.  Covers the key edge-AI skills from the job description:
- Quantization
- ONNX graph export
- Inference-engine–agnostic deployment (ONNX Runtime, TFLite, eIQ)

Dynamic quantization is chosen because:
1. Requires no calibration dataset — practical for production deployment.
2. Works well for linear layers (dominant in TCN/CNN FC heads).
3. Provides meaningful model-size reduction without accuracy cliffs.

For static quantization (higher accuracy preservation), a calibration loader
can be passed to ``quantize_static``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def export_onnx(
    model: nn.Module,
    input_shape: tuple[int, ...],
    save_path: Path | str,
    opset: int = 17,
    device: str = "cpu",
) -> Path:
    """Export a PyTorch model to ONNX format.

    Parameters
    ----------
    model:       trained nn.Module (will be set to eval mode)
    input_shape: (batch, T, C) — batch dimension should be 1 for edge
    save_path:   output .onnx file path
    opset:       ONNX opset version
    device:      device to run the dummy forward pass on

    Returns
    -------
    Path to the exported .onnx file.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device).eval()
    dummy = torch.randn(*input_shape, dtype=torch.float32, device=device)

    torch.onnx.export(
        model,
        dummy,
        str(save_path),
        opset_version=opset,
        input_names=["imu_window"],
        output_names=["logits"],
        dynamic_axes={
            "imu_window": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        do_constant_folding=True,
    )
    size_mb = save_path.stat().st_size / 1e6
    logger.info("ONNX exported → %s  (%.2f MB)", save_path, size_mb)
    return save_path


def quantize_dynamic_onnx(
    onnx_path: Path | str,
    save_path: Path | str,
) -> Path:
    """Apply ONNX Runtime dynamic INT8 quantization.

    Quantizes MatMul and Gemm nodes — the dominant operations in
    the classifier head — reducing model size ~4× with minimal accuracy loss.
    """
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise ImportError("onnxruntime is not installed: pip install onnxruntime") from exc

    onnx_path = Path(onnx_path)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(
        str(onnx_path),
        str(save_path),
        weight_type=QuantType.QInt8,
    )

    fp32_mb = onnx_path.stat().st_size / 1e6
    int8_mb = save_path.stat().st_size / 1e6
    logger.info(
        "Dynamic INT8 quantized → %s  (%.2f MB → %.2f MB, %.1f%% reduction)",
        save_path,
        fp32_mb,
        int8_mb,
        (1 - int8_mb / fp32_mb) * 100,
    )
    return save_path


def verify_onnx_output(
    pytorch_model: nn.Module,
    onnx_path: Path | str,
    input_shape: tuple[int, ...] = (1, 100, 6),
    atol: float = 1e-4,
) -> bool:
    """Check that ONNX output matches PyTorch output within tolerance."""
    import onnxruntime as ort

    pytorch_model.eval()
    dummy = torch.randn(*input_shape, dtype=torch.float32)

    with torch.no_grad():
        pt_out = pytorch_model(dummy).numpy()

    sess = ort.InferenceSession(str(onnx_path))
    ort_out = sess.run(None, {"imu_window": dummy.numpy()})[0]

    match = np.allclose(pt_out, ort_out, atol=atol)
    logger.info("ONNX output verification: %s (atol=%.1e)", "PASS" if match else "FAIL", atol)
    return match
