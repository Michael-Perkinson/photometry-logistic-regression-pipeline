"""Generate the deterministic synthetic workbook bundled with the project.

The generated traces are simulations for software demonstration and testing.
They are not derived from animals, participants, experiments, or unpublished
measurements.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path("data/photometry_data.xlsx")
DEFAULT_SEED = 2026
SAMPLE_INTERVAL_S = 0.1
TIME_VECTOR = np.round(
    np.arange(-60.0, 60.0 + SAMPLE_INTERVAL_S, SAMPLE_INTERVAL_S), 10
)


def _smooth_noise(rng: np.random.Generator, scale: float) -> np.ndarray:
    """Create low-amplitude, temporally correlated synthetic noise."""
    white_noise = rng.normal(0.0, scale, size=TIME_VECTOR.size + 12)
    kernel = np.hanning(13)
    kernel /= kernel.sum()
    return np.convolve(white_noise, kernel, mode="valid")


def _synthetic_trace(
    rng: np.random.Generator,
    amplitude_range: tuple[float, float],
    width_range: tuple[float, float],
    profile: int,
) -> np.ndarray:
    """Simulate one varied event-aligned z-score trace."""
    amplitude = rng.uniform(*amplitude_range)
    peak_time = rng.uniform(12.0, 22.0) if profile == 5 else rng.uniform(1.5, 8.0)
    width = rng.uniform(*width_range)
    if profile == 0:
        width = min(width, rng.uniform(1.2, 2.5))
    elif profile == 1:
        width = max(width, rng.uniform(7.0, 12.0))

    response = amplitude * np.exp(-0.5 * ((TIME_VECTOR - peak_time) / width) ** 2)
    response[TIME_VECTOR < 0] = 0.0

    if profile == 2:
        tail_start = max(0.0, peak_time)
        tail = amplitude * rng.uniform(0.45, 0.8) * np.exp(
            -(TIME_VECTOR - tail_start) / rng.uniform(25.0, 50.0)
        )
        tail[TIME_VECTOR < tail_start] = 0.0
        response += tail
    elif profile == 3:
        second_peak_time = peak_time + rng.uniform(10.0, 24.0)
        response += amplitude * rng.uniform(0.35, 0.85) * np.exp(
            -0.5
            * ((TIME_VECTOR - second_peak_time) / rng.uniform(2.5, 7.0)) ** 2
        )
    elif profile == 4:
        negative_peak_time = peak_time + rng.uniform(8.0, 18.0)
        response -= amplitude * rng.uniform(0.25, 0.65) * np.exp(
            -0.5
            * ((TIME_VECTOR - negative_peak_time) / rng.uniform(3.0, 8.0)) ** 2
        )

    if rng.random() < 0.35:
        shoulder_time = peak_time + rng.uniform(4.0, 15.0)
        response += amplitude * rng.uniform(0.1, 0.35) * np.exp(
            -0.5 * ((TIME_VECTOR - shoulder_time) / rng.uniform(4.0, 10.0)) ** 2
        )

    slow_drift = rng.uniform(0.03, 0.18) * np.sin(
        TIME_VECTOR / rng.uniform(10.0, 28.0) + rng.uniform(0.0, 2 * np.pi)
    )
    linear_drift = rng.uniform(-0.0025, 0.0025) * TIME_VECTOR
    baseline_offset = rng.normal(0.0, 0.15)
    noise = _smooth_noise(rng, rng.uniform(0.25, 0.65))
    return response + slow_drift + linear_drift + baseline_offset + noise


def _class_frame(
    rng: np.random.Generator,
    subject_count: int,
    subject_prefix: str,
    amplitude_range: tuple[float, float],
    width_range: tuple[float, float],
    profile_offset: int = 0,
) -> pd.DataFrame:
    """Build one class sheet with a time column and synthetic subject traces."""
    columns: dict[str, np.ndarray] = {"Time (s)": TIME_VECTOR}
    for subject_number in range(1, subject_count + 1):
        profile = (subject_number - 1 + profile_offset) % 6
        columns[f"{subject_prefix}_subject_{subject_number:02d}"] = _synthetic_trace(
            rng, amplitude_range, width_range, profile
        )
    return pd.DataFrame(columns)


def generate_workbook(output_path: Path, seed: int = DEFAULT_SEED) -> Path:
    """Write a deterministic two-class synthetic example workbook."""
    rng = np.random.default_rng(seed)
    positive = _class_frame(
        rng,
        subject_count=12,
        subject_prefix="positive",
        amplitude_range=(1.4, 4.2),
        width_range=(2.0, 9.0),
    )
    negative = _class_frame(
        rng,
        subject_count=18,
        subject_prefix="negative",
        amplitude_range=(0.35, 2.2),
        width_range=(1.2, 7.0),
        profile_offset=2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        positive.to_excel(writer, sheet_name="positive_class", index=False)
        negative.to_excel(writer, sheet_name="negative_class", index=False)
        workbook = writer.book
        workbook.properties.creator = (
            "Photometry Logistic Regression Pipeline contributors"
        )
        workbook.properties.lastModifiedBy = (
            "Photometry Logistic Regression Pipeline contributors"
        )
        workbook.properties.title = "Synthetic photometry example data"
        workbook.properties.subject = "Simulated data for software demonstration"
        workbook.properties.description = (
            "Deterministic synthetic traces; not derived from real measurements"
        )
        workbook.properties.created = datetime(2026, 1, 1)
        workbook.properties.modified = datetime(2026, 1, 1)

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    generated_path = generate_workbook(arguments.output, arguments.seed)
    print(f"Generated synthetic workbook: {generated_path}")
