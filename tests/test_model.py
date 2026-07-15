import numpy as np

from photometry_pipeline.features import FEATURE_NAMES, extract_custom_features
from photometry_pipeline.model import ModelResults, run_loocv_pipeline


def _build_sequences() -> tuple[np.ndarray, np.ndarray]:
    n_samples = 8
    seq_len = 200
    midpoint = seq_len // 2

    sequences = np.zeros((n_samples, seq_len), dtype=float)
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=int)

    for i in range(n_samples):
        amplitude = 4.0 if labels[i] == 1 else 1.5
        sequences[i, midpoint : midpoint + 5] = [
            0.0,
            amplitude / 2,
            amplitude,
            amplitude / 2,
            0.0,
        ]

    return sequences, labels


def test_run_loocv_pipeline_returns_consistent_outputs():
    sequences, labels = _build_sequences()
    n_samples = len(labels)

    results = run_loocv_pipeline(
        sequences,
        labels,
        extract_custom_features,
        FEATURE_NAMES,
        n_permutations=2,
    )

    assert isinstance(results, ModelResults)
    assert len(results.y_true) == n_samples
    assert len(results.y_pred) == n_samples
    assert len(results.y_scores) == n_samples
    assert 0.0 <= results.mean_balanced_accuracy <= 1.0
    assert 0.0 <= results.roc_auc <= 1.0
    assert set(results.final_features).issubset(set(FEATURE_NAMES))
    assert len(results.selected_c_values) == n_samples
    exceedances = sum(
        score >= results.mean_balanced_accuracy
        for score in results.permuted_accuracies
    )
    assert results.permutation_p_value == (exceedances + 1) / 3
    assert results.permutation_p_value >= 1 / 3


def test_run_loocv_pipeline_is_reproducible_with_seed():
    sequences, labels = _build_sequences()

    first = run_loocv_pipeline(
        sequences,
        labels,
        extract_custom_features,
        FEATURE_NAMES,
        n_permutations=5,
        random_seed=123,
    )
    second = run_loocv_pipeline(
        sequences,
        labels,
        extract_custom_features,
        FEATURE_NAMES,
        n_permutations=5,
        random_seed=123,
    )

    assert first.permuted_accuracies == second.permuted_accuracies
    assert first.permutation_p_value == second.permutation_p_value
    assert first.selected_c_values == second.selected_c_values


def test_run_loocv_pipeline_supports_strict_permutations():
    sequences, labels = _build_sequences()

    results = run_loocv_pipeline(
        sequences,
        labels,
        extract_custom_features,
        FEATURE_NAMES,
        n_permutations=2,
        retune_permutations=True,
        random_seed=7,
    )

    assert results.retune_permutations is True
    assert len(results.permuted_accuracies) == 2
