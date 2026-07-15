import numpy as np
import pytest
from photometry_pipeline.features import (
    detect_initial_peak,
    event_index_from_time,
    extract_custom_features,
    sample_interval_from_time,
)


def test_detect_initial_peak_simple_peak():
    # Create a sequence with one clear peak after midpoint
    seq = np.zeros(200)
    seq[100:105] = [0, 1, 5, 1, 0]  # peak at index 102
    mid_point = 100

    peak_index, peak_value = detect_initial_peak(seq, mid_point)

    assert isinstance(peak_index, int)
    assert isinstance(peak_value, float)
    assert peak_index == 102
    assert peak_value == pytest.approx(5.0)


def test_detect_initial_peak_no_peak():
    # Flat post-event region should just pick argmax
    seq = np.concatenate([np.zeros(100), np.zeros(100)])
    mid_point = 100

    peak_index, peak_value = detect_initial_peak(seq, mid_point)

    assert isinstance(peak_index, int)
    assert isinstance(peak_value, float)
    assert peak_value == pytest.approx(0.0)


def test_extract_custom_features_flat_signal():
    # Two flat sequences (no response)
    seqs = np.zeros((2, 200))
    features, times, observed = extract_custom_features(seqs, sample_interval=0.1)

    assert features.shape == (2, 3)
    # AUC difference, max response, duration should all be ~0
    assert np.allclose(features, 0.0)
    assert all(t == 0.0 for t in times)
    assert all(o == 1 for o in observed)


def test_extract_custom_features_with_peak():
    # One sequence with a clear peak after event
    seq = np.zeros(200)
    seq[100:105] = [0, 1, 5, 1, 0]
    seqs = np.array([seq])

    features, times, observed = extract_custom_features(seqs, sample_interval=0.1)

    auc_diff, max_resp, dur_above = features[0]

    assert features.shape == (1, 3)
    # AUC difference should not be flat zero (could be positive or negative)
    assert not np.isclose(auc_diff, 0.0)
    assert max_resp > 0
    assert dur_above > 0
    assert times[0] == pytest.approx(dur_above)
    assert observed[0] == 1


def test_event_index_from_time_finds_zero():
    # Event (t = 0) sits at index 50 on an off-centre axis (midpoint is 100).
    time_vector = np.linspace(-5.0, 14.9, 200)  # dt = 0.1, zero at index 50
    assert event_index_from_time(time_vector) == 50


def test_sample_interval_from_time():
    time_vector = np.linspace(-30.0, 30.0, 601)  # 0.1 s spacing
    assert sample_interval_from_time(time_vector) == pytest.approx(0.1)


def test_time_vector_matches_explicit_settings():
    # Passing a symmetric time vector must reproduce the midpoint/0.1 defaults.
    seq = np.zeros(200)
    seq[100:105] = [0, 1, 5, 1, 0]
    seqs = np.array([seq])
    time_vector = np.linspace(-10.0, 9.9, 200)  # zero at index 100, dt = 0.1

    from_time = extract_custom_features(seqs, time_vector)
    from_defaults = extract_custom_features(seqs, sample_interval=0.1)

    assert np.allclose(from_time[0], from_defaults[0])
