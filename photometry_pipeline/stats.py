"""
Statistical analysis utilities for the photometry pipeline.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import StatisticalResult, logrank_test
from scipy.stats import ttest_ind

from photometry_pipeline.config import defaults
from photometry_pipeline.features import event_index_from_time

log = logging.getLogger(__name__)


def _split_feature_by_label(
    df: pd.DataFrame, feature: str
) -> tuple[pd.Series, pd.Series]:
    """Return positive and negative values for a feature (NaNs dropped)."""
    positive = df.loc[df["label"] == 1, feature].dropna()
    negative = df.loc[df["label"] == 0, feature].dropna()
    return positive, negative


def run_ttests(features_df: pd.DataFrame) -> pd.DataFrame:
    """Run Welch's t-tests for each feature between positive and negative."""
    results: list[dict[str, str | float]] = []

    for feature in features_df.columns.drop("label"):
        positive_values, negative_values = _split_feature_by_label(
            features_df, feature)
        t_stat, p_val = ttest_ind(
            positive_values, negative_values, equal_var=False, nan_policy="omit"
        )
        results.append(
            {
                "Feature": feature,
                "t-statistic": float(t_stat),
                "p-value": float(p_val),
            }
        )

    log.info("Completed Welch's t-tests for %d features", len(results))
    return pd.DataFrame(results)


def run_survival_analysis(
    event_times: list[float] | np.ndarray,
    event_observed: list[int] | np.ndarray,
    groups: list[int] | np.ndarray,
) -> tuple[KaplanMeierFitter, KaplanMeierFitter, StatisticalResult]:
    """Run Kaplan–Meier survival analysis and log-rank test."""
    df = pd.DataFrame(
        {"time": event_times, "event": event_observed, "group": groups})
    kmf_positive, kmf_negative = KaplanMeierFitter(), KaplanMeierFitter()

    kmf_positive.fit(
        df.loc[df["group"] == 1, "time"],
        event_observed=df.loc[df["group"] == 1, "event"],
        label="Positive",
    )
    kmf_negative.fit(
        df.loc[df["group"] == 0, "time"],
        event_observed=df.loc[df["group"] == 0, "event"],
        label="Negative",
    )

    results = logrank_test(
        df.loc[df["group"] == 1, "time"],
        df.loc[df["group"] == 0, "time"],
        event_observed_A=df.loc[df["group"] == 1, "event"],
        event_observed_B=df.loc[df["group"] == 0, "event"],
    )

    p = results.p_value
    if p < 1e-3:
        log.info("Survival analysis complete (log-rank p < 0.001)")
    else:
        log.info("Survival analysis complete (log-rank p = %.3f)", p)

    return kmf_positive, kmf_negative, results


def compute_group_means(
    sequences: np.ndarray,
    labels: np.ndarray,
    mid_point: int,
    threshold_frac: float = defaults.DEFAULT_DURATION_THRESHOLD_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute mean +/- SEM per group and the fractional-response thresholds."""
    positive_mask = labels == 1
    negative_mask = labels == 0

    positive_mean = sequences[positive_mask].mean(axis=0)
    negative_mean = sequences[negative_mask].mean(axis=0)

    positive_sem = sequences[positive_mask].std(
        axis=0) / np.sqrt(positive_mask.sum())
    negative_sem = sequences[negative_mask].std(axis=0) / np.sqrt(negative_mask.sum())

    # Thresholds at threshold_frac of the max post-event increase from baseline
    positive_baseline = positive_mean[:mid_point].mean()
    negative_baseline = negative_mean[:mid_point].mean()

    positive_max_post = positive_mean[mid_point:].max()
    negative_max_post = negative_mean[mid_point:].max()

    positive_threshold = positive_baseline + threshold_frac * (
        positive_max_post - positive_baseline
    )
    negative_threshold = negative_baseline + threshold_frac * (negative_max_post - negative_baseline)

    log.info(
        "Computed group means (n_positive=%d, n_negative=%d) and thresholds",
        positive_mask.sum(),
        negative_mask.sum(),
    )

    return (
        positive_mean,
        negative_mean,
        positive_sem,
        negative_sem,
        positive_threshold,
        negative_threshold,
    )


def _build_signal_exports(
    time_vector: np.ndarray,
    positive_mean: np.ndarray,
    positive_sem: np.ndarray,
    negative_mean: np.ndarray,
    negative_sem: np.ndarray,
    positive_threshold: float,
    negative_threshold: float,
    threshold_frac: float = defaults.DEFAULT_DURATION_THRESHOLD_FRAC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build mean-signal and threshold export tables."""
    positive_signal_df = pd.DataFrame(
        {
            "Time (s)": time_vector,
            "Positive Mean Signal": positive_mean,
            "Positive SEM": positive_sem,
        }
    )
    negative_signal_df = pd.DataFrame(
        {
            "Time (s)": time_vector,
            "Negative Mean Signal": negative_mean,
            "Negative SEM": negative_sem,
        }
    )
    threshold_df = pd.DataFrame(
        {
            "Group": ["Positive", "Negative"],
            f"{int(round(threshold_frac * 100))}% Max Threshold": [
                positive_threshold,
                negative_threshold,
            ],
        }
    )

    positive_above = positive_mean >= positive_threshold
    positive_crossings = np.where(np.diff(positive_above.astype(int)) != 0)[0]
    negative_above = negative_mean >= negative_threshold
    negative_crossings = np.where(np.diff(negative_above.astype(int)) != 0)[0]

    positive_crossing_point = (
        {
            "Time (s)": time_vector[positive_crossings[0]],
            "Positive Signal at Threshold": positive_mean[positive_crossings[0]],
        }
        if positive_crossings.size > 0
        else {}
    )
    negative_crossing_point = (
        {
            "Time (s)": time_vector[negative_crossings[0]],
            "Negative Signal at Threshold": negative_mean[negative_crossings[0]],
        }
        if negative_crossings.size > 0
        else {}
    )
    crossing_points_df = pd.DataFrame(
        [positive_crossing_point, negative_crossing_point]
    )

    return positive_signal_df, negative_signal_df, threshold_df, crossing_points_df


def _build_pairwise_scatter_df(
    features_df: pd.DataFrame, ttest_df: pd.DataFrame
) -> pd.DataFrame | None:
    """Build the significant-features-plus-control scatter export."""
    significant_features = ttest_df.loc[ttest_df["p-value"] < 0.05, "Feature"].tolist()
    non_significant = ttest_df.loc[ttest_df["p-value"] >= 0.05, "Feature"].tolist()

    features_to_plot = significant_features.copy()
    if non_significant:
        features_to_plot.append(non_significant[0])

    if not features_to_plot:
        return None

    ordered_unique = list(dict.fromkeys(features_to_plot))
    return features_df[ordered_unique + ["label"]].copy()


def run_all_stats(
    sequences: np.ndarray,
    labels: np.ndarray,
    time_vector: np.ndarray,
    feature_extractor,
    feature_names: list[str],
    threshold_frac: float = defaults.DEFAULT_DURATION_THRESHOLD_FRAC,
) -> dict:
    """Run all statistical analyses and return both raw objects and DataFrames."""

    X, event_times, event_observed = feature_extractor(sequences)
    features_df = pd.DataFrame(X, columns=feature_names)
    features_df["label"] = labels
    log.info("Extracted features: %s", feature_names)

    ttest_df = run_ttests(features_df)

    kmf_positive, kmf_negative, logrank = run_survival_analysis(
        event_times, event_observed, labels
    )
    survival_df = pd.DataFrame(
        {"event_time": event_times, "event_observed": event_observed, "group": labels}
    )
    logrank_df = pd.DataFrame(
        [{"Test Statistic": logrank.test_statistic, "p-value": logrank.p_value}]
    )

    event_index = event_index_from_time(time_vector)
    positive_mean, negative_mean, positive_sem, negative_sem, positive_threshold, negative_threshold = (
        compute_group_means(
            sequences, labels, mid_point=event_index, threshold_frac=threshold_frac
        )
    )
    positive_signal_df, negative_signal_df, threshold_df, crossing_points_df = (
        _build_signal_exports(
            time_vector,
            positive_mean,
            positive_sem,
            negative_mean,
            negative_sem,
            positive_threshold,
            negative_threshold,
            threshold_frac,
        )
    )
    pairwise_scatter_df = _build_pairwise_scatter_df(features_df, ttest_df)

    return {
        "kmf_positive": kmf_positive,
        "kmf_negative": kmf_negative,
        "logrank": logrank,
        "positive_mean": positive_mean,
        "negative_mean": negative_mean,
        "positive_sem": positive_sem,
        "negative_sem": negative_sem,
        "positive_threshold": positive_threshold,
        "negative_threshold": negative_threshold,
        "features_df": features_df,
        "ttest_df": ttest_df,
        "survival_df": survival_df,
        "logrank_df": logrank_df,
        "positive_signal_df": positive_signal_df,
        "negative_signal_df": negative_signal_df,
        "threshold_df": threshold_df,
        "crossing_points_df": crossing_points_df,
        "pairwise_scatter_df": pairwise_scatter_df,
    }
