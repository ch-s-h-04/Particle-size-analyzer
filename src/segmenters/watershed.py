"""Classical OpenCV watershed segmentation for touching dark particles."""

from __future__ import annotations

import cv2
import numpy as np


def segment_watershed(
    image_bgr: np.ndarray,
    kernel_size: int = 5,
    min_area_px: int = 25,
) -> list[np.ndarray]:
    """Separate particle instances with thresholding, morphology and watershed.

    The sample images use darker particles on a bright background; the Otsu
    inverse threshold is therefore intentional. Return masks in image order.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("A non-empty BGR image is required")
    kernel_size = max(1, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, foreground = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel, iterations=1)
    sure_background = cv2.dilate(opened, kernel, iterations=2)

    distance = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    _, sure_foreground = cv2.threshold(distance, 0.35 * distance.max(), 255, cv2.THRESH_BINARY)
    sure_foreground = sure_foreground.astype(np.uint8)
    unknown = cv2.subtract(sure_background, sure_foreground)
    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image_bgr.copy(), markers)

    masks: list[np.ndarray] = []
    for label in range(2, int(markers.max()) + 1):
        mask = markers == label
        if int(mask.sum()) >= min_area_px:
            masks.append(mask)
    return masks
