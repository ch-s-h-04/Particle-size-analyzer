# Real-Time Computer Vision Particle Size Analyzer

Streamlit dashboard for segmenting microscopy particles, separating overlap with
OpenCV watershed, and measuring calibrated size distributions. A YOLO instance
segmentation option is included for trained, object-specific workflows.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python sample_data/generate_samples.py
streamlit run app.py
```

Upload an image or video, select a backend, and set **microns per pixel** using
your microscope calibration. Video uploads are analysed one selected frame at a
time. The CSV export includes area in pixels and µm², equivalent circular
diameter, bounding-box aspect ratio, and model confidence where available.

## Segmentation backends

| Backend | Best suited to | Considerations |
| --- | --- | --- |
| OpenCV Watershed | Dark particles on a relatively uniform bright background | Fast, no model download; tune the morphological kernel for touching particles. |
| YOLOv8-seg | Object types represented by the chosen trained checkpoint | The stock `yolov8n-seg.pt` model is COCO-trained, so reliable particle detection generally requires a particle-trained model. First use downloads weights. |

The YOLO selector also exposes `yolo26n-seg.pt` for Ultralytics installations
that provide that checkpoint.

## Benchmark

Measured locally with `python benchmark.py` over all three 960×720 generated
fixtures, using a 0.25 YOLO confidence threshold. Latency excludes image IO and
model download; YOLO is warmed up before the timed passes.

| Method | Average latency (ms) | Average detected count |
| --- | ---: | ---: |
| OpenCV Watershed | 52.3 | 9.3 |
| YOLOv8n-seg | 367.3 | 1.3 |

Watershed is the appropriate baseline for these dark synthetic particles: it is
faster and intentionally separates touching objects. The stock YOLOv8n-seg
checkpoint is COCO-trained, not microscopy-trained, explaining its low count;
benchmark a particle-trained segmentation model before choosing YOLO for
production. Re-run `python benchmark.py` on deployment hardware to establish
your own baseline.
