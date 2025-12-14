import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate gesture model on test set.")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="Directory with processed arrays.")
    parser.add_argument("--model_path", type=str, default="models/gesture_cnn.h5", help="Path to trained Keras model.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save evaluation figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    with open(data_dir / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    idx_to_class = {int(k): v for k, v in label_map["index_to_class"].items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    model = tf.keras.models.load_model(args.model_path)
    probs = model.predict(X_test, verbose=0)
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_test, y_pred, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = results_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()
