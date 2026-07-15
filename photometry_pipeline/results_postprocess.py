"""
Postprocessing utilities for the photometry pipeline.

This module converts raw outputs from model.run_loocv_pipeline()
into DataFrames with consistent labels, ready for export.
"""

import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from photometry_pipeline.model import ModelResults

log = logging.getLogger(__name__)


def _as_raw_dict(raw: ModelResults | dict) -> dict:
    """Normalize typed pipeline outputs to a dict for downstream processing."""
    if isinstance(raw, ModelResults):
        return raw.as_dict()
    return raw


def postprocess_ml_results(raw: ModelResults | dict) -> dict:
    """
    Convert raw model pipeline outputs into export-ready DataFrames.
    """
    raw_dict = _as_raw_dict(raw)
    processed: dict[str, pd.DataFrame | None] = {}

    # Confusion matrices
    if "confusion_matrices" in raw_dict and raw_dict["confusion_matrices"]:
        mean_conf_matrix = np.sum(raw_dict["confusion_matrices"], axis=0)
        processed["conf_matrix_counts"] = pd.DataFrame(
            mean_conf_matrix,
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"],
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            row_sums = mean_conf_matrix.sum(axis=1, keepdims=True)
            cm_percent = np.divide(mean_conf_matrix, row_sums, where=row_sums > 0) * 100
        processed["conf_matrix_percent"] = pd.DataFrame(
            cm_percent,
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"],
        )
    else:
        processed["conf_matrix_counts"] = None
        processed["conf_matrix_percent"] = None

    # Classification report
    if "classification_report" in raw_dict:
        processed["classification_report_df"] = pd.DataFrame(
            raw_dict["classification_report"]
        ).transpose()
    else:
        processed["classification_report_df"] = None

    # Feature selection frequencies
    if "feature_counts" in raw_dict and isinstance(raw_dict["feature_counts"], Counter):
        processed["feature_selection_df"] = pd.DataFrame(
            list(raw_dict["feature_counts"].items()),
            columns=["Feature", "Selection Frequency"],
        )
    else:
        processed["feature_selection_df"] = None

    # Model coefficients
    if "final_model" in raw_dict and isinstance(
        raw_dict["final_model"], LogisticRegression
    ):
        coefs = raw_dict["final_model"].coef_[0]
        features = raw_dict.get("final_features", [])
        processed["coefficients_df"] = pd.DataFrame(
            {"Feature": features, "Coefficient": coefs}
        )
    else:
        processed["coefficients_df"] = None

    # ROC curve
    if {"fpr", "tpr", "thresholds", "roc_auc"} <= raw_dict.keys():
        processed["roc_df"] = pd.DataFrame(
            {
                "False Positive Rate": raw_dict["fpr"],
                "True Positive Rate": raw_dict["tpr"],
                "Thresholds": raw_dict["thresholds"],
                "roc_auc": raw_dict["roc_auc"],
            }
        )
    else:
        processed["roc_df"] = None

    # Permutation results
    permutation_keys = {
        "permuted_accuracies",
        "mean_balanced_accuracy",
        "permutation_p_value",
    }
    if permutation_keys <= raw_dict.keys():
        permuted_accuracies = raw_dict["permuted_accuracies"]
        observed_accuracy = raw_dict["mean_balanced_accuracy"]
        exceedances = sum(
            score >= observed_accuracy for score in permuted_accuracies
        )
        processed["permutation_df"] = pd.DataFrame(
            {"Permuted Balanced Accuracy": permuted_accuracies}
        )
        processed["real_accuracy_df"] = pd.DataFrame(
            {"Real Balanced Accuracy": [observed_accuracy]}
        )
        processed["permutation_summary_df"] = pd.DataFrame(
            {
                "Observed Balanced Accuracy": [observed_accuracy],
                "Permutation P-Value": [raw_dict["permutation_p_value"]],
                "Number of Permutations": [len(permuted_accuracies)],
                "Exceedances": [exceedances],
            }
        )
    else:
        processed["permutation_df"] = None
        processed["real_accuracy_df"] = None
        processed["permutation_summary_df"] = None

    log.info("Postprocess complete, keys: %s", list(processed.keys()))

    return processed


def build_exportable_results(
    ml_results: dict, stats_results: dict
) -> dict[str, pd.DataFrame | None]:
    """
    Combine ML + stats results into a dict of DataFrames,
    restricted to exportable outputs only.
    """
    # Build group summary DataFrame
    if all(
        k in stats_results
        for k in [
            "positive_mean",
            "positive_sem",
            "negative_mean",
            "negative_sem",
            "positive_threshold",
            "negative_threshold",
        ]
    ):
        group_summary_df = pd.DataFrame(
            {
                "Group": ["Positive", "Negative"],
                "Mean": [stats_results["positive_mean"], stats_results["negative_mean"]],
                "SEM": [stats_results["positive_sem"], stats_results["negative_sem"]],
                "Threshold": [
                    stats_results["positive_threshold"],
                    stats_results["negative_threshold"],
                ],
            }
        )
    else:
        group_summary_df = None

    export_dict = {
        # ML-related
        "Confusion Matrix Counts": ml_results.get("conf_matrix_counts"),
        "Confusion Matrix Percentages": ml_results.get("conf_matrix_percent"),
        "Classification Report": ml_results.get("classification_report_df"),
        "Feature Selection Frequency": ml_results.get("feature_selection_df"),
        "Model Coefficients": ml_results.get("coefficients_df"),
        "ROC Curve Data": ml_results.get("roc_df"),
        "Permutation Test Summary": ml_results.get("permutation_summary_df"),
        "Permutation Test Results": ml_results.get("permutation_df"),
        "Real Balanced Accuracy": ml_results.get("real_accuracy_df"),
        # Stats-related
        "Extracted Features": stats_results.get("features_df"),
        "T-Test Results": stats_results.get("ttest_df"),
        "Full Correlation Matrix": (
            stats_results["features_df"].corr().abs()
            if "features_df" in stats_results
            else None
        ),
        "Survival Data": stats_results.get("survival_df"),
        "LogRank Test Results": stats_results.get("logrank_df"),
        "Positive Signal": stats_results.get("positive_signal_df"),
        "Negative Signal": stats_results.get("negative_signal_df"),
        "Thresholds": stats_results.get("threshold_df"),
        "Threshold Crossings": stats_results.get("crossing_points_df"),
        "Pairwise Scatter Data": stats_results.get("pairwise_scatter_df"),
        "Group Summary": group_summary_df,
    }

    return export_dict
