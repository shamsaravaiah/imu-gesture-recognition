# IMU Gesture Recognition — Project Description

## Overview

This project implements an end-to-end **Edge AI pipeline** for real-time gesture recognition using **Inertial Measurement Unit (IMU)** sensor data. It covers the full lifecycle from synthetic data generation and model training to deployment on embedded hardware (Arduino Nano 33 BLE).

The system recognizes **five distinct hand/arm gestures** using a 6-axis IMU (3-axis accelerometer + 3-axis gyroscope), processes raw sensor readings through a lightweight **Conv1D Convolutional Neural Network**, and deploys the quantized model to microcontrollers via **TensorFlow Lite Micro**.

---

## Gestures Recognized

| Gesture | Description |
|---------|-------------|
| `PUNCH` | Forward thrust motion |
| `CIRCLE` | Circular wrist rotation |
| `SWIPE_LEFT` | Lateral swipe to the left |
| `SWIPE_RIGHT` | Lateral swipe to the right |
| `SHAKE` | Rapid oscillating shake |

---

## Architecture

### Input

- **Sensor axes:** `ax, ay, az` (accelerometer) + `gx, gy, gz` (gyroscope)
- **Window size:** 50 time steps (sampled at ~100 Hz → ~500 ms per window)
- **Stride:** 25 samples (50% overlap for continuous inference)
- **Input shape:** `(50, 6)`

### Model: Conv1D CNN

```
Input (50 × 6)
    ↓
Conv1D (64 filters, kernel 3, ReLU) + BatchNorm + MaxPool
    ↓
Conv1D (128 filters, kernel 3, ReLU) + BatchNorm + MaxPool
    ↓
GlobalAveragePooling1D
    ↓
Dense (64, ReLU) + Dropout
    ↓
Dense (5, Softmax)
```

Conv1D was chosen over LSTM for lower latency and smaller memory footprint on microcontrollers, with comparable accuracy on the windowed gesture patterns.

### Quantization

Two TFLite variants are exported:

- **Float32** — `gesture_model.tflite` — full precision inference
- **INT8** — `gesture_model_int8.tflite` — full integer quantization for deployment

INT8 quantization reduces model size and speeds up inference on hardware accelerators and microcontrollers with minimal accuracy loss (see `results/model_comparison.csv`).

---

## Pipeline

```
data_generation.py
    ↓  Synthesizes labeled CSVs (data/raw/*.csv)
preprocessing.py
    ↓  Windowing, min-max scaling, train/val/test split (data/processed/)
train.py
    ↓  Trains Conv1D model, saves checkpoint (models/gesture_cnn.h5)
evaluate.py
    ↓  Classification report + confusion matrix (results/)
convert_tflite.py
    ↓  Exports float & INT8 TFLite models, generates Arduino sketch
benchmark.py
    ↓  Latency profiling: float vs INT8 (results/latency_benchmark.png)
```

---

## Project Structure

```
imu-gesture-recognition/
├── src/
│   ├── data_generation.py     # Synthetic IMU data synthesis
│   ├── preprocessing.py       # Windowing, scaling, splitting
│   ├── train.py               # Keras model training
│   ├── evaluate.py            # Accuracy, F1, confusion matrix
│   ├── convert_tflite.py      # TFLite float/INT8 export + Arduino codegen
│   └── benchmark.py           # Latency benchmarking
├── data/
│   ├── raw/                   # circle.csv, punch.csv, shake.csv, ...
│   └── processed/             # X_train.npy, label_map.json, scaler_params.json, ...
├── models/
│   ├── gesture_cnn.h5
│   ├── gesture_model.tflite
│   └── gesture_model_int8.tflite
├── results/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   ├── latency_benchmark.png
│   └── model_comparison.csv
├── notebooks/
│   └── exploration.ipynb      # EDA: raw signal plots and descriptive stats
├── arduino/
│   └── gesture_inference.ino  # TFLite Micro sketch with embedded INT8 model
├── docs/
│   └── architecture.md        # Design rationale and trade-offs
├── requirements.txt
└── README.md
```

---

## Data

Data is **synthetically generated** with parametrized waveforms, noise injection, and amplitude jitter to simulate realistic IMU readings for each gesture class. This enables controlled experimentation and avoids the need for physical data collection during development.

### Preprocessing

- **Sliding window** segmentation (window=50, stride=25)
- **Min-max scaling** to `[-1, 1]` per axis, saved in `scaler_params.json`
- **Stratified split**: training / validation / test sets
- Labels encoded via `label_map.json`

---

## Deployment: Arduino Nano 33 BLE

The `convert_tflite.py` script auto-generates `arduino/gesture_inference.ino`, which contains:

- The INT8 TFLite model embedded as a C byte array
- Min-max scaler constants for on-device normalization
- Label name array for classification output
- TFLite Micro inference loop (mock IMU reads by default — replace with real sensor driver)

The sketch is ready to flash to any **Arduino Nano 33 BLE / BLE Sense** or compatible board running TensorFlow Lite Micro, with a `delay(10)` loop targeting ~100 Hz sampling.

---

## Dependencies

| Package | Role |
|---------|------|
| `tensorflow >= 2.13` | Model training, TFLite conversion & interpreter |
| `numpy >= 1.24` | Array operations, windowing, TFLite I/O |
| `pandas >= 2.0` | CSV I/O and tabular summaries |
| `scikit-learn >= 1.3` | Dataset splitting, accuracy/F1 metrics |
| `matplotlib >= 3.7` | Training curves, confusion matrix, benchmark plots |
| `seaborn >= 0.12` | Heatmaps and violin plots |
| `jupyter >= 1.0` | Notebook-based exploration |

Install with:

```bash
pip install -r requirements.txt
```

---

## Quick Start

```bash
python src/data_generation.py   # Generate raw CSVs
python src/preprocessing.py     # Window, scale, split
python src/train.py             # Train the Conv1D model
python src/evaluate.py          # Evaluate and plot results
python src/convert_tflite.py    # Export TFLite + generate Arduino sketch
python src/benchmark.py         # Profile inference latency
```

---

## License

MIT — see [LICENSE](LICENSE).
