"""Particle measurement utilities shared by all segmentation backends."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import pandas as pd


MEASUREMENT_COLUMNS = [
    "particle_id", "area_px2", "area_um2", "equivalent_diameter_px",
    "equivalent_diameter_um", "bbox_width_px", "bbox_height_px",
    "aspect_ratio", "confidence",
]


def measure_particles(
    masks: Sequence[np.ndarray],
    microns_per_pixel: float,
    confidences: Sequence[float | None] | None = None,
) -> pd.DataFrame:
    """Calculate calibrated measurements for each binary instance mask.

    ``microns_per_pixel`` must be positive. Masks with no foreground pixels are
    skipped so callers can safely pass model output directly.
    """
    if microns_per_pixel <= 0:
        raise ValueError("microns_per_pixel must be greater than zero")
    if confidences is not None and len(confidences) != len(masks):
        raise ValueError("confidences must have one value for every mask")

    rows: list[dict[str, float | int | None]] = []
    for mask_index, mask in enumerate(masks):
        binary = np.asarray(mask, dtype=np.uint8) > 0
        area_px2 = int(np.count_nonzero(binary))
        if area_px2 == 0:
            continue
        x, y, width, height = cv2.boundingRect(binary.astype(np.uint8))
        del x, y  # Only dimensions are part of the tabular report.
        diameter_px = 2.0 * np.sqrt(area_px2 / np.pi)
        short_side = min(width, height)
        aspect_ratio = max(width, height) / short_side if short_side else np.nan
        confidence = confidences[mask_index] if confidences is not None else None
        rows.append({
            "particle_id": len(rows) + 1,
            "area_px2": area_px2,
            "area_um2": area_px2 * microns_per_pixel**2,
            "equivalent_diameter_px": diameter_px,
            "equivalent_diameter_um": diameter_px * microns_per_pixel,
            "bbox_width_px": width,
            "bbox_height_px": height,
            "aspect_ratio": aspect_ratio,
            "confidence": confidence,
        })
    return pd.DataFrame(rows, columns=MEASUREMENT_COLUMNS)


def summary_metrics(measurements: pd.DataFrame, inference_ms: float) -> dict[str, float | int]:
    """Return dashboard-ready aggregate particle statistics."""
    diameters = measurements["equivalent_diameter_um"] if not measurements.empty else pd.Series(dtype=float)
    return {
        "particle_count": int(len(measurements)),
        "mean_diameter_um": float(diameters.mean()) if not diameters.empty else 0.0,
        "d50_um": float(diameters.median()) if not diameters.empty else 0.0,
        "inference_ms": float(inference_ms),
    }
