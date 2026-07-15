"""
Feature extraction utilities for the photometry pipeline.

The event onset and sampling interval are derived from the recording's time
vector where one is available (event = the sample nearest t = 0; sampling
interval = the median spacing of the time axis). When no time vector is passed
the functions fall back to the midpoint of each sequence and a configured
default interval, which keeps them usable as standalone helpers.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import simpson
from scipy.signal import find_peaks, savgol_filter

from photometry_pipeline.config import defaults

# Global list of feature names used throughout the pipeline
FEATURE_NAMES = ["auc_difference", "max_response", "duration_above_threshold"]


def event_index_from_time(time_vector: NDArray[np.float64]) -> int:
    """Return the index of the sample nearest t = 0 (the event onset)."""
    return int(np.argmin(np.abs(np.asarray(time_vector, dtype=float))))


def sample_interval_from_time(time_vector: NDArray[np.float64]) -> float:
    """Return the sampling interval (seconds/sample) as the median of dt."""
    diffs = np.diff(np.asarray(time_vector, dtype=float))
    if diffs.size == 0:
        return float(defaults.DEFAULT_SAMPLE_INTERVAL)
    return float(np.median(diffs))


def _odd_window(requested: int, sequence_length: int) -> int:
    """Clamp a Savitzky-Golay window to an odd value that fits the sequence."""
    return min(requested, sequence_length // 2 * 2 + 1)


def detect_initial_peak(
    sequence: np.ndarray,
    event_index: int,
    *,
    sample_interval: float = defaults.DEFAULT_SAMPLE_INTERVAL,
    search_duration_s: float = defaults.DEFAULT_PEAK_SEARCH_S,
    refine_back_s: float = defaults.DEFAULT_PEAK_REFINE_BACK_S,
    refine_fwd_s: float = defaults.DEFAULT_PEAK_REFINE_FWD_S,
    similarity_threshold: float = defaults.DEFAULT_PEAK_SIMILARITY,
    prominence: float = defaults.DEFAULT_PEAK_PROMINENCE,
    savgol_window: int = defaults.DEFAULT_SAVGOL_WINDOW,
    savgol_polyorder: int = defaults.DEFAULT_SAVGOL_POLYORDER,
) -> tuple[int, float]:
    """Detect the earliest meaningful peak after the event onset."""
    search_duration = int(round(search_duration_s / sample_interval))
    refine_back = int(round(refine_back_s / sample_interval))
    refine_fwd = int(round(refine_fwd_s / sample_interval))

    win_len = _odd_window(savgol_window, len(sequence))
    smoothed_sequence = savgol_filter(
        sequence, window_length=win_len, polyorder=savgol_polyorder
    )

    post_event = smoothed_sequence[event_index : event_index + search_duration]
    pre_event_mean = np.mean(smoothed_sequence[:event_index])
    peaks, _ = find_peaks(post_event, prominence=prominence)

    if len(peaks) == 0:
        peak_index = int(np.argmax(post_event))
        return event_index + peak_index, float(sequence[event_index + peak_index])

    first_peak_index = peaks[0]

    # Refine search around first peak
    restricted_start = max(first_peak_index - refine_back, 0)
    restricted_end = min(first_peak_index + refine_fwd, len(post_event))
    restricted_event = post_event[restricted_start:restricted_end]

    restricted_peaks, _ = find_peaks(restricted_event, prominence=prominence)
    restricted_peaks = restricted_peaks + restricted_start

    if len(restricted_peaks) == 0:
        return event_index + first_peak_index, float(
            sequence[event_index + first_peak_index]
        )

    restricted_heights = post_event[restricted_peaks] - pre_event_mean
    max_height_index = int(np.argmax(restricted_heights))
    max_height = restricted_heights[max_height_index]

    # Keep peaks within similarity threshold of tallest one
    valid_peaks = [
        (restricted_peaks[i], restricted_heights[i])
        for i in range(len(restricted_peaks))
        if round(restricted_heights[i], 1)
        >= round(max_height * similarity_threshold, 1)
    ]

    if valid_peaks:
        earliest_peak = min(valid_peaks, key=lambda x: x[0])
        return event_index + int(earliest_peak[0]), float(
            sequence[event_index + earliest_peak[0]]
        )

    return event_index + restricted_peaks[max_height_index], float(
        sequence[event_index + restricted_peaks[max_height_index]]
    )


def extract_custom_features(
    sequences: np.ndarray,
    time_vector: NDArray[np.float64] | None = None,
    *,
    sample_interval: float | None = None,
    event_index: int | None = None,
    auc_window_s: float = defaults.DEFAULT_AUC_WINDOW_S,
    duration_threshold_frac: float = defaults.DEFAULT_DURATION_THRESHOLD_FRAC,
    savgol_window: int = defaults.DEFAULT_SAVGOL_WINDOW,
    savgol_polyorder: int = defaults.DEFAULT_SAVGOL_POLYORDER,
    search_duration_s: float = defaults.DEFAULT_PEAK_SEARCH_S,
    refine_back_s: float = defaults.DEFAULT_PEAK_REFINE_BACK_S,
    refine_fwd_s: float = defaults.DEFAULT_PEAK_REFINE_FWD_S,
    peak_prominence: float = defaults.DEFAULT_PEAK_PROMINENCE,
    peak_similarity: float = defaults.DEFAULT_PEAK_SIMILARITY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract features (AUC difference, max response, duration above threshold).

    If ``time_vector`` is given, the sampling interval and event onset are read
    from it; otherwise ``sample_interval`` (defaulting to the configured value)
    and the per-sequence midpoint are used.
    """
    if time_vector is not None:
        if sample_interval is None:
            sample_interval = sample_interval_from_time(time_vector)
        if event_index is None:
            event_index = event_index_from_time(time_vector)
    if sample_interval is None:
        sample_interval = float(defaults.DEFAULT_SAMPLE_INTERVAL)

    features = []
    event_times = []
    event_observed = []
    peak_indices = []

    window_samples = int(auc_window_s / sample_interval)

    for seq in sequences:
        ev = event_index if event_index is not None else len(seq) // 2
        pre_event, post_event = seq[:ev], seq[ev:]
        initial_peak_index, max_post = detect_initial_peak(
            seq,
            ev,
            sample_interval=sample_interval,
            search_duration_s=search_duration_s,
            refine_back_s=refine_back_s,
            refine_fwd_s=refine_fwd_s,
            similarity_threshold=peak_similarity,
            prominence=peak_prominence,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
        )

        peak_indices.append(initial_peak_index)

        # AUC difference (pre vs post event, over the configured window)
        pre_event_window = pre_event[-window_samples:]
        post_event_window = post_event[:window_samples]
        auc_pre = simpson(pre_event_window, dx=sample_interval)
        auc_post = simpson(post_event_window, dx=sample_interval)
        auc_difference = auc_post - auc_pre

        # Max response amplitude
        baseline_pre_mean = np.mean(pre_event)
        max_response = max_post - baseline_pre_mean

        # Duration above threshold after peak
        threshold = baseline_pre_mean + duration_threshold_frac * max_response
        post_peak_event = post_event[initial_peak_index - ev :]
        above_threshold_indices = np.where(post_peak_event > threshold)[0]
        duration_above_threshold = len(above_threshold_indices) * sample_interval

        features.append([auc_difference, max_response, duration_above_threshold])
        event_times.append(duration_above_threshold)
        event_observed.append(1)  # all events considered observed

    return np.array(features), np.array(event_times), np.array(event_observed)
