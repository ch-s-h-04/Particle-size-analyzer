"""Generate synthetic microscopy-style particle images for local testing.

The images contain uneven illumination, sensor noise, isolated particles, and
deliberately overlapping particles so the watershed backend can be benchmarked
without downloading a dataset.

Run from the project root:
    python sample_data/generate_samples.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (720, 960)  # height, width
OUTPUT_DIR = Path(__file__).resolve().parent / "generated"


def _background(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Create a gently varying, noisy bright-field microscopy background."""
    y, x = np.mgrid[0:height, 0:width]
    illumination = 224 + 12 * (x / width) - 17 * (y / height)
    vignette = 10 * (((x - width / 2) / width) ** 2 + ((y - height / 2) / height) ** 2)
    sensor_noise = rng.normal(0, 5.5, size=(height, width))
    image = np.clip(illumination - vignette + sensor_noise, 0, 255)
    return image.astype(np.uint8)


def _draw_particle(
    image: np.ndarray,
    center: tuple[int, int],
    axes: tuple[int, int],
    angle: float,
    intensity: int,
    rng: np.random.Generator,
) -> None:
    """Draw an irregular, softly shaded elliptical particle."""
    mask = np.zeros_like(image)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, thickness=-1, lineType=cv2.LINE_AA)

    particle_noise = rng.normal(0, 6, size=image.shape)
    texture = np.clip(intensity + particle_noise, 0, 255).astype(np.uint8)
    image[mask > 0] = texture[mask > 0]
    cv2.ellipse(image, center, axes, angle, 0, 360, max(10, intensity - 38), thickness=2, lineType=cv2.LINE_AA)


def make_image(seed: int, particle_count: int, overlap_probability: float) -> np.ndarray:
    """Create one BGR image with a reproducible mixture of particles."""
    rng = np.random.default_rng(seed)
    height, width = IMAGE_SIZE
    gray = _background(height, width, rng)
    centers: list[tuple[int, int]] = []

    for index in range(particle_count):
        axes = (int(rng.integers(12, 42)), int(rng.integers(10, 35)))
        if centers and rng.random() < overlap_probability:
            anchor_x, anchor_y = centers[int(rng.integers(0, len(centers)))]
            center = (
                int(np.clip(anchor_x + rng.normal(0, axes[0] * 0.85), 45, width - 45)),
                int(np.clip(anchor_y + rng.normal(0, axes[1] * 0.85), 45, height - 45)),
            )
        else:
            center = (int(rng.integers(45, width - 45)), int(rng.integers(45, height - 45)))

        _draw_particle(
            gray,
            center=center,
            axes=axes,
            angle=float(rng.uniform(0, 180)),
            intensity=int(rng.integers(72, 145)),
            rng=rng,
        )
        centers.append(center)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main() -> None:
    """Write three increasingly difficult sample images to sample_data/generated."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configurations = (
        ("01_sparse_particles.png", 7, 0.10),
        ("02_mixed_particles.png", 18, 0.38),
        ("03_dense_overlapping_particles.png", 32, 0.68),
    )
    for image_name, count, overlap in configurations:
        output_path = OUTPUT_DIR / image_name
        if not cv2.imwrite(str(output_path), make_image(seed=count, particle_count=count, overlap_probability=overlap)):
            raise RuntimeError(f"Could not write {output_path}")
        print(f"Created {output_path}")


if __name__ == "__main__":
    main()
