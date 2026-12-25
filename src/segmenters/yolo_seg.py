"""Ultralytics instance-segmentation wrapper with lazy model loading."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    """Load and cache an Ultralytics segmentation checkpoint on first use."""
    try:
        from ultralytics import YOLO
    except ImportError as error:  # Keeps the watershed mode usable without ML extras.
        raise RuntimeError("Ultralytics is not installed. Install requirements.txt to use YOLO segmentation.") from error
    return YOLO(model_name)


def segment_yolo(
    image_bgr: np.ndarray,
    confidence_threshold: float = 0.25,
    model_name: str = "yolov8n-seg.pt",
) -> tuple[list[np.ndarray], list[float]]:
    """Extract per-instance full-resolution masks and associated confidences.

    ``yolo26n-seg.pt`` can be selected when an installed Ultralytics release and
    checkpoint support it. Checkpoints are downloaded by Ultralytics on demand.
    """
    model = _load_model(model_name)
    result = model.predict(image_bgr, conf=confidence_threshold, verbose=False)[0]
    if result.masks is None or result.boxes is None:
        return [], []

    raw_masks = result.masks.data.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy().astype(float).tolist()
    height, width = image_bgr.shape[:2]
    masks = [
        cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0.5
        for mask in raw_masks
    ]
    return masks, confidences
