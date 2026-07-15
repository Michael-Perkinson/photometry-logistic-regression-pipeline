"""Cross-validation, tuning, and fitting mechanics for logistic models."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, LeaveOneOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from photometry_pipeline.config import defaults

log = logging.getLogger(__name__)


@dataclass(slots=True)
class OuterCvResults:
    """Accumulator for the parallel outputs of outer CV folds."""

    y_true: list[int] = field(default_factory=list)
    y_pred: list[int] = field(default_factory=list)
    y_scores: list[float] = field(default_factory=list)
    confusion_matrices: list[NDArray[np.int64]] = field(default_factory=list)
    accuracies: list[float] = field(default_factory=list)
    selected_features: list[list[str]] = field(default_factory=list)
    selected_c_values: list[float] = field(default_factory=list)

    def append(
        self,
        evaluation: tuple[int, int, float, NDArray[np.int64], float],
        selected_features: list[str],
        selected_c: float,
    ) -> None:
        """Append one fold without exposing parallel-list bookkeeping."""
        y_true, y_pred, y_score, confusion, accuracy = evaluation
        self.y_true.append(y_true)
        self.y_pred.append(y_pred)
        self.y_scores.append(y_score)
        self.confusion_matrices.append(confusion)
        self.accuracies.append(accuracy)
        self.selected_features.append(selected_features)
        self.selected_c_values.append(selected_c)


def _select_features(
    frame: pd.DataFrame,
    feature_names: list[str],
    threshold: float,
) -> list[str]:
    """Drop highly correlated features above a given threshold."""
    correlations = frame.corr().abs()
    upper_triangle = correlations.where(
        np.triu(np.ones(correlations.shape), k=1).astype(bool)
    )
    dropped = [
        column
        for column in upper_triangle.columns
        if any(upper_triangle[column] > threshold)
    ]
    return [feature for feature in feature_names if feature not in dropped]


def _build_pipeline(C: float, random_state: int) -> Pipeline:
    """Build the scaled L1-logistic pipeline for one regularisation strength."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    penalty="l1",
                    solver="liblinear",
                    max_iter=1000,
                    random_state=random_state,
                    C=C,
                ),
            ),
        ]
    )


def _build_inner_cv(y: NDArray[np.int64], random_state: int) -> StratifiedKFold:
    """Choose the largest viable stratified inner CV up to five folds."""
    non_zero_counts = np.bincount(y)
    non_zero_counts = non_zero_counts[non_zero_counts > 0]
    if len(non_zero_counts) < 2:
        raise ValueError(
            "Hyperparameter tuning requires both classes in training data."
        )

    split_count = min(5, int(non_zero_counts.min()))
    if split_count < 2:
        raise ValueError(
            "Need at least two samples per class in the training split for tuning."
        )
    return StratifiedKFold(
        n_splits=split_count, shuffle=True, random_state=random_state
    )


def _tune_c(
    features: NDArray[np.float64],
    labels: NDArray[np.int64],
    c_values: NDArray[np.float64],
    random_state: int,
) -> float:
    """Tune regularisation strength inside a training split."""
    search = GridSearchCV(
        _build_pipeline(C=1.0, random_state=random_state),
        {"clf__C": c_values},
        cv=_build_inner_cv(labels, random_state),
        scoring="balanced_accuracy",
    )
    search.fit(features, labels)
    return search.best_params_["clf__C"]


def _train_and_evaluate(
    train_features: NDArray[np.float64],
    train_labels: NDArray[np.int64],
    test_features: NDArray[np.float64],
    test_labels: NDArray[np.int64],
    C: float,
    random_state: int,
) -> tuple[int, int, float, NDArray[np.int64], float]:
    """Fit and evaluate one outer fold."""
    pipeline = _build_pipeline(C, random_state)
    pipeline.fit(train_features, train_labels)
    prediction = pipeline.predict(test_features)
    score = float(pipeline.decision_function(test_features)[0])
    return (
        int(test_labels[0]),
        int(prediction[0]),
        score,
        confusion_matrix(test_labels, prediction, labels=[0, 1]),
        float(accuracy_score(test_labels, prediction)),
    )


def run_outer_cv(
    features_df: pd.DataFrame,
    labels: NDArray[np.int64],
    feature_names: list[str],
    loo: LeaveOneOut,
    c_values: NDArray[np.float64],
    correlation_threshold: float,
    model_random_state: int,
) -> OuterCvResults:
    """Run fold-local feature selection, tuning, and evaluation."""
    results = OuterCvResults()
    fold_count = loo.get_n_splits(features_df)
    log.info("Starting LOOCV with %d folds", fold_count)

    for fold_index, (train_index, test_index) in enumerate(
        loo.split(features_df), start=1
    ):
        train_df = features_df.iloc[train_index]
        test_df = features_df.iloc[test_index]
        train_labels, test_labels = labels[train_index], labels[test_index]
        selected = _select_features(train_df, feature_names, correlation_threshold)
        train_features = train_df[selected].to_numpy(dtype=float)
        test_features = test_df[selected].to_numpy(dtype=float)
        selected_c = _tune_c(
            train_features, train_labels, c_values, model_random_state
        )
        evaluation = _train_and_evaluate(
            train_features,
            train_labels,
            test_features,
            test_labels,
            selected_c,
            model_random_state,
        )
        results.append(evaluation, selected, selected_c)
        log.debug("Completed LOOCV fold %d/%d", fold_index, fold_count)

    return results


def run_permutation_test(
    features_df: pd.DataFrame,
    labels: NDArray[np.int64],
    feature_names: list[str],
    loo: LeaveOneOut,
    n_permutations: int,
    observed_accuracy: float,
    c_values: NDArray[np.float64],
    outer_results: OuterCvResults,
    retune: bool,
    rng: np.random.Generator,
    correlation_threshold: float,
    model_random_state: int,
) -> tuple[list[float], float]:
    """Run a label-permutation test that mirrors the outer evaluation loop."""
    permuted_accuracies: list[float] = []
    for _ in tqdm(range(n_permutations), desc="Permutation test", ncols=80):
        permuted_labels = rng.permutation(labels)
        permuted_true: list[int] = []
        permuted_predicted: list[int] = []

        for fold_index, (train_index, test_index) in enumerate(loo.split(features_df)):
            train_df = features_df.iloc[train_index]
            test_df = features_df.iloc[test_index]
            train_labels = permuted_labels[train_index]
            test_labels = permuted_labels[test_index]
            if retune:
                selected = _select_features(
                    train_df, feature_names, correlation_threshold
                )
                selected_c = _tune_c(
                    train_df[selected].to_numpy(dtype=float),
                    train_labels,
                    c_values,
                    model_random_state,
                )
            else:
                selected = outer_results.selected_features[fold_index]
                selected_c = outer_results.selected_c_values[fold_index]

            evaluation = _train_and_evaluate(
                train_df[selected].to_numpy(dtype=float),
                train_labels,
                test_df[selected].to_numpy(dtype=float),
                test_labels,
                selected_c,
                model_random_state,
            )
            permuted_true.append(evaluation[0])
            permuted_predicted.append(evaluation[1])

        permuted_accuracies.append(
            float(balanced_accuracy_score(permuted_true, permuted_predicted))
        )

    exceedances = sum(score >= observed_accuracy for score in permuted_accuracies)
    return permuted_accuracies, (exceedances + 1) / (n_permutations + 1)


def fit_final_model(
    features_df: pd.DataFrame,
    labels: NDArray[np.int64],
    feature_names: list[str],
    outer_results: OuterCvResults,
    feature_frequency: float,
    c_values: NDArray[np.float64],
    model_random_state: int,
) -> tuple[LogisticRegression, list[str], float]:
    """Select common fold features and fit the final descriptive model."""
    feature_counts = Counter(
        feature for fold in outer_results.selected_features for feature in fold
    )
    minimum_count = len(outer_results.selected_features) * feature_frequency
    final_features = [
        feature for feature, count in feature_counts.items() if count >= minimum_count
    ] or feature_names
    final_c = _tune_c(
        features_df[final_features].to_numpy(dtype=float),
        labels,
        c_values,
        model_random_state,
    )
    pipeline = _build_pipeline(final_c, model_random_state)
    pipeline.fit(features_df[final_features], labels)
    return pipeline.named_steps["clf"], final_features, final_c
