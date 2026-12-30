# Real-Time Computer Vision Object & Particle Size Analyzer

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://particle-size-analyzergit-dwedfb5rbwq5gnpvyphrgt.streamlit.app)

An interactive Python and Streamlit web application that automates microscopy particle size analysis—replacing 15–30 minutes of manual measurement with sub-100 ms instance segmentation, calibrated physical sizing, and live Particle Size Distribution (PSD) analytics.

## Live Demo
- **Web App:** [particle-size-analyzergit-dwedfb5rbwq5gnpvyphrgt.streamlit.app](https://particle-size-analyzergit-dwedfb5rbwq5gnpvyphrgt.streamlit.app)
- **Built-in Test Fixtures:** Use the **Load sample image** dropdown in the sidebar to test immediately without uploading files.
- **Demo Video:** *(Add your 2-minute Unlisted YouTube / Google Drive link here once recorded)*

## Key Features
- **Dual Segmentation Backends:** Toggle between classical **OpenCV Watershed** (distance transform + morphological operations for touching/overlapping particles) and **Ultralytics YOLOv8n-seg** / **YOLO26n-seg** instance segmentation.
- **Physical Calibration & Geometry:** Converts binary masks into real-world measurements using a configurable **microns per pixel** scale:
  - Area ($\text{px}^2$ and $\mu\text{m}^2$)
  - Equivalent circular diameter ($d = 2\sqrt{A / \pi}$)
  - Bounding-box aspect ratio
  - Inference latency (ms) and confidence scores (for YOLO models)
- **Interactive Analytics Dashboard:** Side-by-side original vs. labeled overlay view with high-contrast ID/diameter pills, KPI summary cards (particle count, mean diameter, D50/median, inference latency), and a live **Plotly PSD histogram + cumulative curve**.
- **Video & CSV Export:** Supports image uploads and frame-by-frame video analysis, with one-click per-particle **CSV report export**.

## Project Structure
```text
Particle-size-analyzer/
├── app.py                        # Streamlit dashboard & UI controls
├── benchmark.py                  # Latency & detection-count benchmark CLI
├── packages.txt                  # System libs for Streamlit Cloud (libgl1, libglib2.0-0)
├── requirements.txt              # Python dependencies
├── src/
│   ├── metrics.py                # Area, equivalent diameter, aspect ratio, calibration
│   └── segmenters/
│       ├── watershed.py          # OpenCV Watershed pipeline
│       └── yolo_seg.py           # Ultralytics YOLOv8 / YOLO26 segmentation wrapper
└── sample_data/
    ├── generate_samples.py       # Synthetic noisy/overlapping microscopy generator
    └── generated/                # Three 960×720 test fixtures
```

## Quick Start (Local)
```powershell
git clone https://github.com/ch-s-h-04/Particle-size-analyzer.git
cd Particle-size-analyzer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python sample_data/generate_samples.py
streamlit run app.py
```

## Segmentation Backends

| Backend | Best Suited To | Considerations |
| --- | --- | --- |
| **OpenCV Watershed** | Dark particles on a relatively uniform bright background | Fast, no model download; tune the morphological kernel slider for touching particles. |
| **YOLOv8n-seg** | Object types represented by the chosen trained checkpoint | Stock `yolov8n-seg.pt` is COCO-trained, so microscopy use generally requires a particle-trained checkpoint. First use downloads weights. |

The YOLO selector also exposes `yolo26n-seg.pt` for Ultralytics installations that provide that checkpoint.

## Benchmarks
Measured locally with `python benchmark.py` over all three 960×720 generated fixtures (`0.25` YOLO confidence threshold; latency excludes image I/O and model download; YOLO is warmed up before timed passes):

| Method | Average Latency (ms) | Average Detected Count |
| --- | ---: | ---: |
| **OpenCV Watershed** | 52.3 | 9.3 |
| **YOLOv8n-seg (stock COCO)** | 367.3 | 1.3 |

*Takeaway:* Watershed is **~7× faster** and reliably separates touching objects on these dark synthetic microscopy fixtures. The stock `yolov8n-seg.pt` checkpoint is COCO-trained rather than microscopy-trained, which explains its lower detection count; benchmark a particle-trained segmentation model before choosing YOLO for production. Re-run `python benchmark.py` on deployment hardware to establish your own baseline.

## Limitations & Future Work
- **Domain Shift in Stock YOLO:** Using a fine-tuned microscopy checkpoint (e.g., trained on open datasets from Roboflow Universe) is required to unlock YOLO's full potential on real particle imagery.
- **Evaluation Metrics:** Add ground-truth mask evaluation (IoU, precision/recall, count error) to `benchmark.py` alongside latency.
- **Automated Calibration:** Add scale-bar OCR to auto-populate `microns_per_pixel` from raw microscope exports.
