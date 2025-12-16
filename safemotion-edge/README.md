# SafeMotion Edge

> **On-device IMU sensor fusion and predictive risk analytics for industrial worker safety.**

A production-scale Edge AI system that classifies wearable IMU motion streams in real time,
predicts near-term safety risk before incidents occur, and deploys a quantized model (INT8 ONNX)
on constrained edge hardware — with a FastAPI serving layer and Streamlit monitoring dashboard.

---

## Architecture

```
Raw IMU Stream (acc/gyro @ 50–200 Hz)
         │
         ▼
┌─────────────────────────┐
│  Signal Processing      │  Butterworth LPF, gravity separation,
│  & Windowing            │  sliding window (2s, 50% overlap)
└─────────────┬───────────┘
              │
              ▼
┌─────────────────────────┐
│  Feature Extraction     │  Time-domain (12 stats/channel)
│                         │  Frequency-domain (FFT, band power, entropy)
└─────────────┬───────────┘
              │
      ┌───────┴────────┐
      │                │
      ▼                ▼
┌───────────┐   ┌──────────────┐
│ Classical │   │  Deep Model  │  1D-CNN  or  TCN
│ RF/XGBoost│   │  (PyTorch)   │  (temporal convolutional net)
└───────────┘   └──────┬───────┘
                       │
                       ▼
              ┌──────────────────┐
              │ Risk Prediction  │  Short-horizon binary forecaster
              │ Head             │  (will risk occur in next N windows?)
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │ INT8 ONNX Export │  4× size reduction, ~3× latency speedup
              └────────┬─────────┘
                       │
         ┌─────────────┴──────────────┐
         │                            │
         ▼                            ▼
┌──────────────────┐      ┌───────────────────────┐
│  Edge Runtime    │      │  FastAPI Server        │
│  (ONNX Runtime)  │      │  /predict  /health     │
│  <10ms latency   │      │  /stats    /alerts     │
└────────┬─────────┘      └───────────┬────────────┘
         │                            │
         ▼                            ▼
┌──────────────────────────────────────────────────┐
│  Risk Scorer + Alert Engine                       │
│  EMA smoothing → consecutive-window threshold     │
│  → alert with cooldown → event log + webhook      │
└──────────────────┬───────────────────────────────┘
                   │
                   ▼
         ┌──────────────────┐
         │ Streamlit         │
         │ Dashboard         │
         └──────────────────┘
```

---

## Datasets

| Dataset | Sensors | Hz | Subjects | Used for |
|---|---|---|---|---|
| [PAMAP2](https://archive.ics.uci.edu/dataset/231) | 3× IMU (wrist/chest/ankle) + HR | 100 | 9 | Main training |
| [SisFall](http://sistemic.udea.edu.co) | ADXL345 + ITG3200 + MMA8451Q | 200 | 38 | Fall detection |
| [UCI-HAR](https://archive.ics.uci.edu/dataset/240) | Smartphone IMU | 50 | 30 | Cross-dataset transfer test |

Risk label mapping:
- `0 = normal` — walking, sitting, standing, typical daily activities
- `1 = high_risk` — stairs, asymmetric bending, stumble patterns
- `2 = fall` — all SisFall fall codes (F01–F15)

---

## Project Structure

```
safemotion-edge/
├── config/
│   └── config.yaml              # All hyperparameters and paths
├── safemotion/
│   ├── data/
│   │   ├── loaders/             # PAMAP2, SisFall, UCI-HAR parsers
│   │   ├── preprocessing.py     # Resampling, filtering, gravity separation
│   │   └── windowing.py         # Sliding-window segmentation
│   ├── features/
│   │   ├── time_domain.py       # 12 statistical features per channel
│   │   ├── frequency_domain.py  # FFT, band power, spectral entropy
│   │   └── pipeline.py          # Parallel batch extraction
│   ├── models/
│   │   ├── baseline.py          # Random Forest + XGBoost pipelines
│   │   ├── cnn1d.py             # 1D-CNN with BatchNorm + GELU
│   │   ├── tcn.py               # Temporal Convolutional Network (dilated causal)
│   │   └── risk_head.py         # Short-horizon binary risk predictor
│   ├── training/
│   │   ├── trainer.py           # Training loop, early stopping, checkpointing
│   │   ├── evaluator.py         # Metrics, safety KPIs, confusion matrix
│   │   └── cross_validation.py  # LOSO cross-validation (subject-level)
│   ├── inference/
│   │   ├── quantizer.py         # ONNX export + dynamic INT8 quantization
│   │   ├── benchmark.py         # Latency/throughput profiling table
│   │   └── runtime.py           # Edge inference wrapper (ONNX Runtime)
│   ├── monitoring/
│   │   ├── risk_scorer.py       # EMA smoothing + consecutive-window alerting
│   │   └── alert_engine.py      # Alert policies, event log, escalation
│   └── api/
│       ├── app.py               # FastAPI server
│       └── schemas.py           # Pydantic request/response models
├── dashboard/
│   └── app.py                   # Streamlit monitoring dashboard
├── scripts/
│   ├── train_all.py             # End-to-end training orchestrator
│   ├── evaluate.py              # Cross-dataset transfer evaluation
│   └── benchmark.py            # Edge benchmark runner
└── tests/                       # 23 unit tests (all passing)
```

---

## Quickstart

### 1. Activate the virtual environment

```bash
source ../IMU/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train all models

```bash
python scripts/train_all.py --model all
# Quick test (5 epochs):
python scripts/train_all.py --quick
```

### 4. Cross-dataset evaluation (UCI-HAR transfer)

```bash
python scripts/evaluate.py
```

### 5. Edge benchmark

```bash
python scripts/benchmark.py
```

### 6. Start the API server

```bash
make serve
# → http://localhost:8000/docs
```

### 7. Open the monitoring dashboard

```bash
make dashboard
# → http://localhost:8501
```

---

## API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "worker_id": "worker-001",
    "window": [[0.1, 9.8, 0.2, 0.01, -0.02, 0.03], ...]
  }'
```

Response:
```json
{
  "worker_id": "worker-001",
  "predicted_class": 0,
  "risk_label": "normal",
  "probabilities": {"normal": 0.91, "high_risk": 0.07, "fall": 0.02},
  "risk_score": 0.09,
  "alert_level": "none",
  "alert_fired": false,
  "ema_risk_score": 0.08,
  "latency_ms": 4.2
}
```

---

## Model Evaluation Strategy

**Why LOSO (Leave-One-Subject-Out)?**

A safety system deployed on a factory worker must perform on people it has never seen before.
Standard train/test splits share subjects across sets — inflating reported accuracy by up to 20%.
LOSO is the only honest evaluation protocol for wearable sensor ML.

**Safety-critical metrics (beyond accuracy):**

| Metric | Target | Rationale |
|---|---|---|
| Sensitivity (recall on risk≥1) | > 0.90 | Missing a fall is worse than a false alarm |
| False alarm rate | < 0.10 | Alert fatigue leads operators to ignore alerts |
| F1 Macro | > 0.85 | Balanced performance across 3 imbalanced classes |
| Inference latency (ONNX INT8) | < 15ms | Headroom for firmware + sensor pipeline overhead |

---

## Edge Deployment Notes

The quantized ONNX model targets:
- **NXP i.MX RT1060** (eIQ / TFLite Micro) — Cortex-M7, 600MHz
- **Qualcomm SA8295** (SNPE) — automotive-grade NPU
- **Nordic nRF9160** — ultra-low-power wearable SoC

Export path: `artifacts/onnx/tcn_quantized.onnx`

Size comparison (approximate):

| Format | Size | Mean latency |
|---|---|---|
| PyTorch FP32 | ~1.2 MB | 18ms |
| ONNX FP32 | ~1.1 MB | 12ms |
| ONNX INT8 | ~0.3 MB | 5ms |

---

## Makefile Commands

```bash
make train          # Full training pipeline
make train-quick    # 5-epoch quick run for testing
make eval           # Cross-dataset evaluation
make benchmark      # Edge latency benchmarking
make serve          # Start FastAPI server
make dashboard      # Open Streamlit dashboard
make test           # Run all 23 unit tests
make lint           # Ruff linting
make clean          # Remove artefacts and cache
```

---

## Resume Bullets (after completion)

- Designed and deployed a full edge AI pipeline for wearable IMU sensor fusion, achieving >90% sensitivity on safety-critical events (falls + high-risk motion) with LOSO cross-validation across 47 subjects.
- Built a quantized TCN model (INT8 ONNX) with <10ms latency, demonstrating 4× model compression and cross-dataset transfer to UCI-HAR for generalisation validation.
- Engineered a production-grade inference system combining real-time risk scoring, EMA-smoothed alerting with cooldown policies, and a FastAPI + Streamlit stack for operator monitoring.
