"""Benchmark OpenCV watershed and YOLOv8n segmentation on generated fixtures.

Run with the project's environment:
    .\\.venv\\Scripts\\python.exe benchmark.py
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from src.segmenters.watershed import segment_watershed
from src.segmenters.yolo_seg import segment_yolo


SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data" / "generated"


def _run_backend(images: list[Path], name: str) -> tuple[float, float]:
    """Return average latency and count, timing segmentation but not image IO."""
    latencies: list[float] = []
    counts: list[int] = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        started = time.perf_counter()
        if name == "Watershed":
            masks = segment_watershed(image)
        else:
            masks, _ = segment_yolo(image, confidence_threshold=0.25, model_name="yolov8n-seg.pt")
        latencies.append((time.perf_counter() - started) * 1000)
        counts.append(len(masks))
        print(f"{name:12} {image_path.name:38} {latencies[-1]:8.1f} ms  {counts[-1]:3} particles")
    return sum(latencies) / len(latencies), sum(counts) / len(counts)


def main() -> None:
    images = sorted(SAMPLE_DIR.glob("*.png"))
    if not images:
        raise FileNotFoundError("No generated samples found. Run sample_data/generate_samples.py first.")

    # Load/download the model outside timed inference, then warm it up once.
    warmup = cv2.imread(str(images[0]), cv2.IMREAD_COLOR)
    segment_yolo(warmup, confidence_threshold=0.25, model_name="yolov8n-seg.pt")

    results = [("OpenCV Watershed", *_run_backend(images, "Watershed")),
               ("YOLOv8n-seg", *_run_backend(images, "YOLO"))]
    print("\nSummary (three generated images; post-warm-up):")
    print("| Method | Average latency (ms) | Average detected count |")
    print("| --- | ---: | ---: |")
    for name, latency, count in results:
        print(f"| {name} | {latency:.1f} | {count:.1f} |")


if __name__ == "__main__":
    main()
