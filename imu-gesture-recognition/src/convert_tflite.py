import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert trained Keras model to TFLite formats.")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="Directory with processed arrays.")
    parser.add_argument("--models_dir", type=str, default="models", help="Directory containing and storing models.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save model comparison.")
    parser.add_argument("--arduino_out", type=str, default="arduino/gesture_inference.ino", help="Path to generated Arduino sketch.")
    parser.add_argument("--rep_samples", type=int, default=100, help="Representative samples for INT8 calibration.")
    parser.add_argument("--latency_samples", type=int, default=200, help="Samples used for latency timing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def keras_accuracy_and_latency(model: tf.keras.Model, X: np.ndarray, y: np.ndarray, n_latency: int) -> Tuple[float, float]:
    probs = model.predict(X, verbose=0)
    y_pred = probs.argmax(axis=1)
    accuracy = accuracy_score(y, y_pred)

    n_latency = min(n_latency, len(X))
    latencies = []
    for i in range(n_latency):
        sample = X[i : i + 1]
        t0 = time.perf_counter()
        _ = model(sample, training=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return float(accuracy), float(np.mean(latencies))


def run_tflite_model(
    model_path: Path,
    X: np.ndarray,
    y: np.ndarray,
    n_latency: int,
) -> Tuple[float, float]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    y_pred = []
    for sample in X:
        input_data = sample[np.newaxis, ...]
        if input_details["dtype"] == np.int8:
            in_scale, in_zero = input_details["quantization"]
            input_data = np.round(input_data / in_scale + in_zero).astype(np.int8)
        else:
            input_data = input_data.astype(np.float32)

        interpreter.set_tensor(input_details["index"], input_data)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details["index"])

        if output_details["dtype"] == np.int8:
            out_scale, out_zero = output_details["quantization"]
            out = (out.astype(np.float32) - out_zero) * out_scale
        y_pred.append(int(np.argmax(out, axis=1)[0]))

    accuracy = accuracy_score(y, np.array(y_pred))

    n_latency = min(n_latency, len(X))
    latencies = []
    for i in range(n_latency):
        sample = X[i : i + 1]
        if input_details["dtype"] == np.int8:
            in_scale, in_zero = input_details["quantization"]
            sample = np.round(sample / in_scale + in_zero).astype(np.int8)
        else:
            sample = sample.astype(np.float32)

        t0 = time.perf_counter()
        interpreter.set_tensor(input_details["index"], sample)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details["index"])
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return float(accuracy), float(np.mean(latencies))


def convert_float_tflite(model: tf.keras.Model, out_path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)


def convert_int8_tflite(model: tf.keras.Model, X_train: np.ndarray, out_path: Path, rep_samples: int) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    rep_data = X_train[:rep_samples]

    def representative_dataset():
        for i in range(len(rep_data)):
            yield [rep_data[i : i + 1].astype(np.float32)]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model_int8 = converter.convert()
    out_path.write_bytes(tflite_model_int8)


def to_c_array_bytes(data: bytes, values_per_line: int = 12) -> str:
    hex_vals = [f"0x{b:02x}" for b in data]
    lines = []
    for i in range(0, len(hex_vals), values_per_line):
        lines.append("  " + ", ".join(hex_vals[i : i + values_per_line]))
    return ",\n".join(lines)


def generate_arduino_sketch(
    int8_model_path: Path,
    scaler_path: Path,
    label_map_path: Path,
    output_path: Path,
) -> None:
    model_bytes = int8_model_path.read_bytes()
    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler = json.load(f)
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    idx_to_class = {int(k): v for k, v in label_map["index_to_class"].items()}
    labels = [idx_to_class[i] for i in range(len(idx_to_class))]

    mins = ", ".join(f"{v:.8f}f" for v in scaler["min"])
    maxs = ", ".join(f"{v:.8f}f" for v in scaler["max"])
    labels_arr = ", ".join(f"\"{name}\"" for name in labels)
    model_c_array = to_c_array_bytes(model_bytes)

    sketch = f"""/*
 Target board: Arduino Nano 33 BLE
 Expected INT8 latency: <30 ms (project benchmark target)
 Tensor arena: 32 KB
 Notes: Replace mock IMU reads with real sensor APIs when deploying.
*/

#include <Arduino.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

const unsigned char g_gesture_model[] = {{
{model_c_array}
}};
const unsigned int g_gesture_model_len = {len(model_bytes)};

constexpr int kNumSamples = 50;
constexpr int kNumAxes = 6;
constexpr int kNumClasses = {len(labels)};
constexpr int kTensorArenaSize = 32 * 1024;

const float kAxisMin[kNumAxes] = {{{mins}}};
const float kAxisMax[kNumAxes] = {{{maxs}}};
const char* kGestureLabels[kNumClasses] = {{{labels_arr}}};

uint8_t tensor_arena[kTensorArenaSize];
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Mock IMU read for demonstration; replace with real IMU driver values.
void ReadMockImuSample(float* sample6dof) {{
  for (int i = 0; i < kNumAxes; ++i) {{
    sample6dof[i] = random(-2000, 2000) / 1000.0f;
  }}
}}

float NormalizeToUnit(float value, float vmin, float vmax) {{
  if (vmax - vmin < 1e-6f) return 0.0f;
  float x = 2.0f * (value - vmin) / (vmax - vmin) - 1.0f;
  if (x > 1.0f) x = 1.0f;
  if (x < -1.0f) x = -1.0f;
  return x;
}}

void setup() {{
  Serial.begin(115200);
  while (!Serial) {{}}

  const tflite::Model* model = tflite::GetModel(g_gesture_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {{
    Serial.println("Model schema mismatch.");
    return;
  }}

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {{
    Serial.println("AllocateTensors() failed.");
    return;
  }}

  input = interpreter->input(0);
  output = interpreter->output(0);
  Serial.println("Gesture inference initialized.");
}}

void loop() {{
  if (!interpreter || !input || !output) {{
    delay(1000);
    return;
  }}

  int idx = 0;
  for (int t = 0; t < kNumSamples; ++t) {{
    float sample[kNumAxes];
    ReadMockImuSample(sample);
    for (int a = 0; a < kNumAxes; ++a) {{
      float norm_val = NormalizeToUnit(sample[a], kAxisMin[a], kAxisMax[a]);
      const float in_scale = input->params.scale;
      const int in_zero = input->params.zero_point;
      int8_t q = (int8_t)round(norm_val / in_scale + in_zero);
      input->data.int8[idx++] = q;
    }}
    delay(10);  // Simulate 100 Hz sampling.
  }}

  unsigned long t0 = micros();
  TfLiteStatus status = interpreter->Invoke();
  unsigned long elapsed_us = micros() - t0;

  if (status != kTfLiteOk) {{
    Serial.println("Inference failed.");
    delay(500);
    return;
  }}

  int best_idx = 0;
  float best_score = -1e9f;
  const float out_scale = output->params.scale;
  const int out_zero = output->params.zero_point;
  for (int i = 0; i < kNumClasses; ++i) {{
    float score = (output->data.int8[i] - out_zero) * out_scale;
    if (score > best_score) {{
      best_score = score;
      best_idx = i;
    }}
  }}

  Serial.print("Prediction: ");
  Serial.print(kGestureLabels[best_idx]);
  Serial.print(" | Confidence: ");
  Serial.print(best_score, 4);
  Serial.print(" | Latency (ms): ");
  Serial.println(elapsed_us / 1000.0f, 3);
  delay(200);
}}
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(sketch, encoding="utf-8")


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    arduino_out = Path(args.arduino_out)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    keras_model_path = models_dir / "gesture_cnn.h5"
    float_tflite_path = models_dir / "gesture_model.tflite"
    int8_tflite_path = models_dir / "gesture_model_int8.tflite"

    X_train = np.load(data_dir / "X_train.npy")
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")

    model = tf.keras.models.load_model(keras_model_path)

    convert_float_tflite(model, float_tflite_path)
    convert_int8_tflite(model, X_train, int8_tflite_path, rep_samples=args.rep_samples)

    keras_acc, keras_lat = keras_accuracy_and_latency(model, X_test, y_test, args.latency_samples)
    float_acc, float_lat = run_tflite_model(float_tflite_path, X_test, y_test, args.latency_samples)
    int8_acc, int8_lat = run_tflite_model(int8_tflite_path, X_test, y_test, args.latency_samples)

    rows: List[Dict[str, float]] = [
        {
            "Model": "Keras (.h5)",
            "Size (KB)": round(os.path.getsize(keras_model_path) / 1024.0, 2),
            "Test Accuracy": round(keras_acc, 4),
            "Avg Latency (ms)": round(keras_lat, 4),
        },
        {
            "Model": "TFLite Float",
            "Size (KB)": round(os.path.getsize(float_tflite_path) / 1024.0, 2),
            "Test Accuracy": round(float_acc, 4),
            "Avg Latency (ms)": round(float_lat, 4),
        },
        {
            "Model": "TFLite INT8",
            "Size (KB)": round(os.path.getsize(int8_tflite_path) / 1024.0, 2),
            "Test Accuracy": round(int8_acc, 4),
            "Avg Latency (ms)": round(int8_lat, 4),
        },
    ]

    comparison = pd.DataFrame(rows)
    comparison_path = results_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(comparison.to_string(index=False))
    print(f"Saved comparison table to {comparison_path}")

    generate_arduino_sketch(
        int8_model_path=int8_tflite_path,
        scaler_path=data_dir / "scaler_params.json",
        label_map_path=data_dir / "label_map.json",
        output_path=arduino_out,
    )
    print(f"Generated Arduino sketch at {arduino_out}")


if __name__ == "__main__":
    main()
