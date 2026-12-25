"""Streamlit dashboard for measuring segmented particles."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.metrics import measure_particles, summary_metrics
from src.segmenters.watershed import segment_watershed
from src.segmenters.yolo_seg import segment_yolo


st.set_page_config(page_title="Particle Size Analyzer", page_icon="🔬", layout="wide")
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data" / "generated"


def decode_upload(uploaded_file) -> np.ndarray | None:
    """Decode an image, or return a selected frame from a video upload."""
    if uploaded_file.type.startswith("image/"):
        data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    suffix = ".mp4" if uploaded_file.type == "video/mp4" else ".avi"
    with tempfile.NamedTemporaryFile(suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        capture = cv2.VideoCapture(temp_file.name)
        frame_count = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        frame_number = st.sidebar.slider("Video frame", 0, frame_count - 1, 0)
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = capture.read()
        capture.release()
    return frame if success else None


def make_overlay(image: np.ndarray, masks: list[np.ndarray], measurements: pd.DataFrame) -> np.ndarray:
    overlay = image.copy()
    rng = np.random.default_rng(7)
    for mask, row in zip(masks, measurements.itertuples()):
        color = tuple(int(value) for value in rng.integers(40, 255, 3))
        overlay[mask] = (0.42 * overlay[mask] + 0.58 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        moments = cv2.moments(mask.astype(np.uint8))
        if moments["m00"]:
            label = f"#{row.particle_id}  {row.equivalent_diameter_um:.1f} um"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale, thickness, padding = 0.56, 1, 5
            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            center_x, center_y = int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
            left = int(np.clip(center_x - text_width // 2 - padding, 0, overlay.shape[1] - text_width - 2 * padding))
            top = int(np.clip(center_y - text_height - baseline - 2 * padding, 0, overlay.shape[0] - text_height - baseline - 2 * padding))
            right, bottom = left + text_width + 2 * padding, top + text_height + baseline + 2 * padding
            # A dark pill with a white border stays readable over every mask colour.
            cv2.rectangle(overlay, (left, top), (right, bottom), (18, 18, 18), thickness=-1, lineType=cv2.LINE_AA)
            cv2.rectangle(overlay, (left, top), (right, bottom), (245, 245, 245), thickness=1, lineType=cv2.LINE_AA)
            cv2.putText(overlay, label, (left + padding, bottom - padding - baseline), font, font_scale,
                        (255, 255, 255), thickness, cv2.LINE_AA)
    return overlay


def psd_figure(diameters: pd.Series) -> go.Figure:
    figure = go.Figure()
    if not diameters.empty:
        figure.add_trace(go.Histogram(x=diameters, name="Count", nbinsx=min(20, max(5, len(diameters)),)))
        ordered = np.sort(diameters.to_numpy())
        figure.add_trace(go.Scatter(x=ordered, y=np.arange(1, len(ordered) + 1) / len(ordered) * 100,
                                    name="Cumulative", yaxis="y2", mode="lines+markers"))
    figure.update_layout(
        title="Particle Size Distribution", xaxis_title="Equivalent diameter (µm)", yaxis_title="Particle count",
        yaxis2=dict(title="Cumulative (%)", overlaying="y", side="right", range=[0, 100]),
        bargap=0.08, legend=dict(orientation="h"), height=350,
    )
    return figure


st.title("Real-Time Object & Particle Size Analyzer")
st.caption("Segment microscopy images or video frames, calibrate pixels to microns, and export measurements.")

with st.sidebar:
    st.header("Controls")
    upload = st.file_uploader("Image or video", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "mp4", "avi"])
    sample_paths = sorted(SAMPLE_DIR.glob("*.png"))
    sample_options = ["None", *[path.name for path in sample_paths]]
    selected_sample = st.selectbox("Load sample image", sample_options, help="Load a generated microscopy fixture without uploading a file.")
    method = st.selectbox("Segmentation method", ["OpenCV Watershed", "YOLOv8-seg"])
    model_name = st.selectbox("YOLO model", ["yolov8n-seg.pt", "yolo26n-seg.pt"], disabled=method != "YOLOv8-seg")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, disabled=method != "YOLOv8-seg")
    kernel_size = st.slider("Morphological kernel", 1, 15, 5, 2, disabled=method != "OpenCV Watershed")
    microns_per_pixel = st.number_input("Microns per pixel", min_value=0.0001, value=1.0, step=0.01, format="%.4f")

if selected_sample != "None":
    image = cv2.imread(str(SAMPLE_DIR / selected_sample), cv2.IMREAD_COLOR)
elif upload is not None:
    image = decode_upload(upload)
else:
    st.info("Upload a microscopy image or a video. Generate test images with `python sample_data/generate_samples.py`.")
    st.stop()
if image is None:
    st.error("The uploaded file could not be decoded.")
    st.stop()

try:
    started = time.perf_counter()
    if method == "OpenCV Watershed":
        masks = segment_watershed(image, kernel_size=kernel_size)
        confidences = None
    else:
        masks, confidences = segment_yolo(image, confidence_threshold=confidence, model_name=model_name)
    latency_ms = (time.perf_counter() - started) * 1000
except Exception as error:
    st.error(f"Segmentation failed: {error}")
    st.stop()

measurements = measure_particles(masks, microns_per_pixel, confidences)
summary = summary_metrics(measurements, latency_ms)
overlay = make_overlay(image, masks, measurements)
original_col, overlay_col = st.columns(2)
original_col.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
overlay_col.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Segmented overlay", use_container_width=True)

metric_cols = st.columns(4)
metric_cols[0].metric("Particles", summary["particle_count"])
metric_cols[1].metric("Mean diameter", f"{summary['mean_diameter_um']:.2f} µm")
metric_cols[2].metric("D50 / median", f"{summary['d50_um']:.2f} µm")
metric_cols[3].metric("Inference", f"{summary['inference_ms']:.1f} ms")

st.plotly_chart(psd_figure(measurements["equivalent_diameter_um"]), use_container_width=True)
st.subheader("Per-particle measurements")
st.dataframe(measurements, use_container_width=True, hide_index=True)
st.download_button("Download CSV report", measurements.to_csv(index=False).encode("utf-8"),
                   file_name="particle_measurements.csv", mime="text/csv")
