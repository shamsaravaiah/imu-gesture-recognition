"""SafeMotion Edge — Streamlit monitoring dashboard.

Provides a real-time operational view:
- Live risk score gauge per worker
- Rolling alert timeline
- Activity distribution from recent windows
- Session statistics (total alerts, false alarms, sensitivity estimate)
- Model evaluation report viewer (LOSO results, confusion matrix)
- Edge benchmark comparison table

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow imports from project root
ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="SafeMotion Edge — Safety Dashboard",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACTS = ROOT / "artifacts"
LOGS = ROOT / "logs"
REPORTS = ARTIFACTS / "reports"


# ── Sidebar ────────────────────────────────────────────────────────────────

st.sidebar.title("SafeMotion Edge")
st.sidebar.caption("Worker Safety · Sensor Fusion · Edge AI")

page = st.sidebar.radio(
    "Navigation",
    ["Live Monitor", "Model Evaluation", "Edge Benchmark", "EDA & Features"],
    index=0,
)

# ── Page: Live Monitor ─────────────────────────────────────────────────────

def page_live_monitor() -> None:
    st.title("🦺 Live Worker Risk Monitor")
    st.caption("Simulated stream — connects to SafeMotion API in production")

    col1, col2, col3, col4 = st.columns(4)

    # Load alert log if available
    alert_log = LOGS / "alerts.jsonl"
    alerts: list[dict] = []
    if alert_log.exists():
        with open(alert_log) as fh:
            alerts = [json.loads(l) for l in fh if l.strip()]

    total_alerts = len(alerts)
    fall_alerts = sum(1 for a in alerts if a.get("alert_level") == "fall")
    high_risk_alerts = sum(1 for a in alerts if a.get("alert_level") == "high_risk")
    workers = len({a.get("worker_id") for a in alerts})

    col1.metric("Total Alerts", total_alerts, delta=None)
    col2.metric("Fall Alerts 🚨", fall_alerts)
    col3.metric("High-Risk Alerts ⚠️", high_risk_alerts)
    col4.metric("Active Workers", workers)

    st.divider()

    if alerts:
        st.subheader("Recent Alerts")
        df = pd.DataFrame(alerts).sort_values("timestamp_unix", ascending=False)
        df["timestamp"] = pd.to_datetime(df["timestamp_unix"], unit="s")
        df = df[["alert_id", "worker_id", "alert_level", "ema_risk_score", "timestamp"]].head(50)
        st.dataframe(
            df.style.applymap(
                lambda v: "background-color: #ff4b4b; color: white"
                if v == "fall"
                else ("background-color: #ffa500" if v == "high_risk" else ""),
                subset=["alert_level"],
            ),
            use_container_width=True,
        )

        st.subheader("Alert Timeline")
        df_all = pd.DataFrame(alerts)
        df_all["timestamp"] = pd.to_datetime(df_all["timestamp_unix"], unit="s")
        fig = px.scatter(
            df_all,
            x="timestamp",
            y="ema_risk_score",
            color="alert_level",
            color_discrete_map={"fall": "#ff4b4b", "high_risk": "#ffa500"},
            title="Risk Score at Alert Events",
            labels={"ema_risk_score": "EMA Risk Score", "timestamp": "Time"},
        )
        fig.add_hline(y=0.65, line_dash="dash", line_color="orange", annotation_text="High-risk threshold")
        fig.add_hline(y=0.80, line_dash="dash", line_color="red", annotation_text="Fall threshold")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No alerts logged yet. Run inference or training first.")


# ── Page: Model Evaluation ─────────────────────────────────────────────────

def page_model_evaluation() -> None:
    st.title("📊 Model Evaluation — LOSO Results")

    report_files = sorted(REPORTS.glob("*.json")) if REPORTS.exists() else []

    if not report_files:
        st.warning(
            "No evaluation reports found. "
            "Run `python scripts/train_all.py` to generate reports."
        )
        st.code("python scripts/train_all.py")
        return

    selected = st.selectbox("Select model report", [f.name for f in report_files])
    report_path = REPORTS / selected

    with open(report_path) as fh:
        report = json.load(fh)

    metrics = report.get("metrics", {})
    history = report.get("history", {})
    model_name = report.get("model", "unknown")

    st.subheader(f"Model: {model_name}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
    col2.metric("F1 Macro", f"{metrics.get('f1_macro', 0):.4f}")
    col3.metric("F1 Weighted", f"{metrics.get('f1_weighted', 0):.4f}")

    safety = metrics.get("safety", {})
    if safety:
        st.divider()
        st.subheader("Safety-Critical Metrics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sensitivity", f"{safety.get('sensitivity', 0):.4f}")
        c2.metric("Specificity", f"{safety.get('specificity', 0):.4f}")
        c3.metric("False Alarm Rate", f"{safety.get('false_alarm_rate', 0):.4f}")
        c4.metric("Missed Detection", f"{safety.get('missed_detection_rate', 0):.4f}")

    per_class = metrics.get("per_class", {})
    if per_class:
        st.divider()
        st.subheader("Per-Class Performance")
        cls_df = pd.DataFrame(per_class).T.reset_index()
        cls_df.columns = ["class", "precision", "recall", "f1", "support"]
        fig = px.bar(
            cls_df,
            x="class",
            y=["precision", "recall", "f1"],
            barmode="group",
            title="Precision / Recall / F1 by Class",
            color_discrete_sequence=["#636EFA", "#EF553B", "#00CC96"],
        )
        st.plotly_chart(fig, use_container_width=True)

    if history and "val_f1" in history:
        st.divider()
        st.subheader("Training Curves")
        hist_df = pd.DataFrame({
            "epoch": range(1, len(history["val_f1"]) + 1),
            "val_f1": history["val_f1"],
            "train_loss": history.get("train_loss", [None] * len(history["val_f1"])),
            "val_loss": history.get("val_loss", [None] * len(history["val_f1"])),
        })
        fig1 = px.line(hist_df, x="epoch", y=["train_loss", "val_loss"], title="Loss")
        fig2 = px.line(hist_df, x="epoch", y="val_f1", title="Validation F1 Macro")
        col_left, col_right = st.columns(2)
        col_left.plotly_chart(fig1, use_container_width=True)
        col_right.plotly_chart(fig2, use_container_width=True)


# ── Page: Edge Benchmark ───────────────────────────────────────────────────

def page_edge_benchmark() -> None:
    st.title("⚡ Edge Inference Benchmark")
    st.caption("Latency and model size comparison: FP32 → INT8 quantization")

    bench_file = REPORTS / "benchmark.json"
    if not bench_file.exists():
        st.warning("No benchmark data found. Run `python scripts/benchmark.py`.")
        st.code("python scripts/benchmark.py")
        return

    with open(bench_file) as fh:
        results = json.load(fh)

    df = pd.DataFrame(results)
    st.dataframe(df, use_container_width=True)

    fig = px.bar(
        df,
        x="backend",
        y=["mean_ms", "p95_ms", "p99_ms"],
        barmode="group",
        title="Inference Latency (ms) — lower is better",
        labels={"value": "Latency (ms)", "backend": "Backend"},
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        df,
        x="backend",
        y="model_size_mb",
        title="Model Size (MB) — lower is better",
        color="backend",
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── Page: EDA & Features ───────────────────────────────────────────────────

def page_eda() -> None:
    st.title("🔬 Exploratory Data Analysis")

    processed_dir = ROOT / "data" / "processed"
    if not processed_dir.exists():
        st.warning(
            "No processed data found. "
            "Run `python scripts/train_all.py --eda-only` to generate."
        )
        return

    parquet_files = list(processed_dir.glob("*.parquet"))
    if not parquet_files:
        st.info("Run the data pipeline to populate processed data.")
        return

    selected = st.selectbox("Dataset", [f.stem for f in parquet_files])
    df = pd.read_parquet(processed_dir / f"{selected}.parquet")
    st.write(f"Shape: {df.shape}")
    st.dataframe(df.head(100), use_container_width=True)

    label_col = "risk_label" if "risk_label" in df.columns else None
    if label_col:
        st.subheader("Class Distribution")
        dist = df[label_col].value_counts().reset_index()
        dist.columns = ["label", "count"]
        dist["label"] = dist["label"].map({0: "normal", 1: "high_risk", 2: "fall"})
        fig = px.pie(dist, names="label", values="count", title="Risk Label Distribution")
        st.plotly_chart(fig, use_container_width=True)

    sensor_cols = [c for c in df.columns if any(k in c for k in ["acc", "gyro"])]
    if sensor_cols:
        st.subheader("Sensor Signal Preview (first 500 samples)")
        sample = df[sensor_cols].head(500)
        fig = px.line(sample.reset_index(), x="index", y=sensor_cols[:6])
        st.plotly_chart(fig, use_container_width=True)


# ── Routing ────────────────────────────────────────────────────────────────

if page == "Live Monitor":
    page_live_monitor()
elif page == "Model Evaluation":
    page_model_evaluation()
elif page == "Edge Benchmark":
    page_edge_benchmark()
elif page == "EDA & Features":
    page_eda()
