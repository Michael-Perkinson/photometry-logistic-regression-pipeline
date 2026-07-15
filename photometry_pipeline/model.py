"""Logistic-regression pipeline for classifying behavioural outcomes."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, fields
from typing import Any, Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneOut

from photometry_pipeline.config import defaults
from photometry_pipeline.model_validation import (
    fit_final_model,
    run_outer_cv,
    run_permutation_test,
)

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ModelResults:
    """Structured outputs from the logistic-regression evaluation pipeline."""

    y_true: list[int]
    y_pred: list[int]
    y_scores: list[float]
    confusion_matrices: list[NDArray[np.int64]]
    mean_conf_matrix: NDArray[np.int64]
    accuracies: list[float]
    overall_accuracy: float
    mean_balanced_accuracy: float
    selected_features: list[list[str]]
    selected_c_values: list[float]
    feature_counts: Counter[str]
    classification_report: dict[str, Any]
    fpr: NDArray[np.float64]
    tpr: NDArray[np.float64]
    roc_auc: float
    thresholds: NDArray[np.float64]
    permuted_accuracies: list[float]
    permutation_p_value: float
    retune_permutations: bool
    random_seed: int
    final_model: LogisticRegression
    final_features: list[str]
    final_c: float

    def as_dict(self) -> dict[str, Any]:
        """Return a shallow dict form for serialization or legacy consumers."""
        return {item.name: getattr(self, item.name) for item in fields(self)}


def run_loocv_pipeline(
    sequences: NDArray[np.float64],
    labels: NDArray[np.int64],
    feature_extractor: Callable,
    feature_names: list[str],
    n_permutations: int = defaults.DEFAULT_N_PERMUTATIONS,
    retune_permutations: bool = False,
    random_seed: int = 42,
    correlation_threshold: float = defaults.DEFAULT_CORRELATION_THRESHOLD,
    feature_frequency: float = defaults.DEFAULT_FEATURE_FREQUENCY,
    c_grid: tuple[float, float, int] = defaults.DEFAULT_C_GRID,
    model_random_state: int = defaults.DEFAULT_MODEL_RANDOM_STATE,
) -> ModelResults:
    """Run outer LOOCV, permutation testing, and final descriptive fitting."""
    extracted_features, _, _ = feature_extractor(sequences)
    features_df = pd.DataFrame(extracted_features, columns=feature_names)
    c_values = np.logspace(*c_grid)
    loo = LeaveOneOut()

    outer = run_outer_cv(
        features_df,
        labels,
        feature_names,
        loo,
        c_values,
        correlation_threshold,
        model_random_state,
    )
    mean_confusion: NDArray[np.int64] = np.sum(
        outer.confusion_matrices, axis=0
    )
    overall_accuracy = float(accuracy_score(outer.y_true, outer.y_pred))
    balanced_accuracy = float(
        balanced_accuracy_score(outer.y_true, outer.y_pred)
    )
    feature_counts = Counter(
        feature for fold in outer.selected_features for feature in fold
    )
    log.info(
        "LOOCV complete. Accuracy = %.3f, balanced accuracy = %.3f",
        overall_accuracy,
        balanced_accuracy,
    )

    report = classification_report(
        outer.y_true,
        outer.y_pred,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        output_dict=True,
        zero_division=0,
    )
    fpr, tpr, thresholds = roc_curve(outer.y_true, outer.y_scores)
    roc_auc = roc_auc_score(outer.y_true, outer.y_scores)
    log.info("Cross-validated ROC AUC = %.2f", roc_auc)

    mode = "strict retuning" if retune_permutations else "fast fixed-fold"
    log.info(
        "Starting permutation test with %d iterations (%s mode)",
        n_permutations,
        mode,
    )
    permuted_accuracies, permutation_p_value = run_permutation_test(
        features_df,
        labels,
        feature_names,
        loo,
        n_permutations,
        balanced_accuracy,
        c_values,
        outer,
        retune_permutations,
        np.random.default_rng(random_seed),
        correlation_threshold,
        model_random_state,
    )
    if permutation_p_value < 1e-3:
        log.info(
            "Permutation test complete (%d permutations, p < 0.001)",
            n_permutations,
        )
    else:
        log.info(
            "Permutation test complete (%d permutations, p = %.3f)",
            n_permutations,
            permutation_p_value,
        )

    final_model, final_features, final_c = fit_final_model(
        features_df,
        labels,
        feature_names,
        outer,
        feature_frequency,
        c_values,
        model_random_state,
    )
    return ModelResults(
        y_true=outer.y_true,
        y_pred=outer.y_pred,
        y_scores=outer.y_scores,
        confusion_matrices=outer.confusion_matrices,
        mean_conf_matrix=mean_confusion,
        accuracies=outer.accuracies,
        overall_accuracy=overall_accuracy,
        mean_balanced_accuracy=balanced_accuracy,
        selected_features=outer.selected_features,
        selected_c_values=outer.selected_c_values,
        feature_counts=feature_counts,
        classification_report=report,
        fpr=fpr,
        tpr=tpr,
        roc_auc=roc_auc,
        thresholds=thresholds,
        permuted_accuracies=permuted_accuracies,
        permutation_p_value=permutation_p_value,
        retune_permutations=retune_permutations,
        random_seed=random_seed,
        final_model=final_model,
        final_features=final_features,
        final_c=final_c,
    )
