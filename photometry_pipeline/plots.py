"""
Plotting utilities for the photometry pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import StatisticalResult
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray

log = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "savefig.format": "svg",
        "savefig.dpi": 300,
        "font.size": 12,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
)


def save_plot(outpath: str | Path) -> None:
    """Save a figure and always close it."""
    try:
        plt.savefig(outpath, bbox_inches="tight")
    except Exception as exc:
        log.error("Failed to save plot to %s: %s", outpath, exc)
        raise
    finally:
        plt.close()


def plot_group_means(
    time_vector: NDArray[np.float64],
    positive_mean: NDArray[np.float64],
    positive_sem: NDArray[np.float64],
    negative_mean: NDArray[np.float64],
    negative_sem: NDArray[np.float64],
    positive_threshold: float,
    negative_threshold: float,
    positive_n: int,
    negative_n: int,
    outpath: str | Path,
) -> None:
    """Plot group means with SEM shading and threshold overlays."""
    plt.figure(figsize=(6, 4))

    positive_mask: NDArray[np.bool_] = positive_mean > positive_threshold
    plt.plot(
        time_vector,
        positive_mean,
        color="red",
        lw=2,
        label=f"Positive (n={positive_n})",
    )
    plt.fill_between(
        time_vector,
        positive_mean - positive_sem,
        positive_mean + positive_sem,
        color="red",
        alpha=0.5,
        zorder=1,
    )
    plt.axhline(positive_threshold, color="red", linestyle=":", lw=1)
    plt.fill_between(
        time_vector,
        positive_mean,
        positive_threshold,
        where=positive_mask.tolist(),
        color="red",
        alpha=0.15,
        zorder=0,
    )

    negative_mask: NDArray[np.bool_] = negative_mean > negative_threshold
    plt.plot(
        time_vector,
        negative_mean,
        color="orange",
        lw=2,
        label=f"Negative (n={negative_n})",
    )
    plt.fill_between(
        time_vector,
        negative_mean - negative_sem,
        negative_mean + negative_sem,
        color="orange",
        alpha=0.5,
        zorder=1,
    )
    plt.axhline(negative_threshold, color="orange", linestyle=":", lw=1)
    plt.fill_between(
        time_vector,
        negative_mean,
        negative_threshold,
        where=negative_mask.tolist(),
        color="orange",
        alpha=0.15,
        zorder=0,
    )

    plt.axvline(x=0, color="black", linestyle="--")
    plt.xlabel("Time (sec)")
    plt.ylabel("z-score")
    plt.xlim(time_vector.min(), time_vector.max())
    plt.legend(frameon=False, loc="upper left")

    save_plot(outpath)


def plot_confusion_matrix_percent(
    cm_percent: pd.DataFrame, outpath: str | Path
) -> None:
    """Plot a confusion matrix heatmap with percentage annotations."""
    plt.figure(figsize=(4, 4))

    arr = cm_percent.to_numpy(dtype=float)

    def fmt_cell(x: float) -> str:
        if np.isnan(x):
            return ""
        if np.isclose(x, 0) or np.isclose(x, 100):
            return f"{int(round(x))}"
        if float(x).is_integer():
            return f"{x:.1f}"
        return f"{x:.2f}"

    annot = np.vectorize(fmt_cell)(arr)
    ax = sns.heatmap(
        cm_percent,
        annot=annot,
        fmt="",
        cmap="YlOrBr",
        cbar_kws={"label": "Percentage"},
        square=True,
        vmin=0,
        vmax=100,
    )

    ax.set_xticklabels(
        [
            str(c).replace("Pred ", "").replace("Predicted ", "")
            for c in cm_percent.columns
        ]
    )
    ax.set_yticklabels(
        [str(i).replace("True ", "").replace("Actual ", "") for i in cm_percent.index],
        rotation=0,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    save_plot(outpath)


def plot_roc(roc_df: pd.DataFrame, outpath: str | Path) -> None:
    """Plot the ROC curve and its AUC label."""
    plt.figure(figsize=(5, 5))
    plt.margins(x=0.02, y=0.02)

    auc = roc_df["roc_auc"].iloc[0] if "roc_auc" in roc_df.columns else None
    label = f"AUC = {auc:.2f}" if auc is not None else "ROC Curve"
    plt.plot(
        roc_df["False Positive Rate"],
        roc_df["True Positive Rate"],
        color="green",
        lw=2,
        marker="o",
        markersize=4,
        label=label,
        zorder=3,
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", lw=1, label="Chance")
    plt.xticks([i / 5 for i in range(6)])
    plt.yticks([i / 5 for i in range(6)])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (sensitivity)")
    plt.legend(frameon=False, loc="lower right")

    save_plot(outpath)


def plot_permutation_hist(
    permuted: list[float], real_acc: float, outpath: str | Path
) -> None:
    """Plot the permutation null distribution against the real score."""
    plt.figure(figsize=(5, 4))
    plt.hist(
        permuted,
        bins=20,
        color="black",
        alpha=0.7,
        edgecolor="white",
        linewidth=0.5,
        histtype="stepfilled",
    )
    plt.axvline(real_acc, color="red", linestyle=":", lw=2)
    plt.xlim(0, 1.0)
    plt.xticks([i / 5 for i in range(6)])
    plt.xlabel("Balanced Accuracy Score (Permuted)")
    plt.ylabel("Frequency")

    save_plot(outpath)


def plot_survival(
    kmf_positive: KaplanMeierFitter,
    kmf_negative: KaplanMeierFitter,
    logrank_results: StatisticalResult,
    outpath: str | Path,
) -> None:
    """Plot Kaplan-Meier survival curves with a log-rank p-value."""
    plt.figure(figsize=(6, 4))
    ax = plt.gca()

    kmf_positive.plot_survival_function(
        ci_show=False, color="red", lw=2, marker="o", ax=ax
    )
    kmf_negative.plot_survival_function(
        ci_show=False, color="orange", lw=2, marker="o", ax=ax
    )

    ax.set_xlabel("Time (sec)")
    ax.set_ylabel("Percentage of Responses\nAbove Threshold")
    ax.set_ylim(0, 1.05)
    max_time = float(
        np.nanmax([kmf_positive.timeline.max(), kmf_negative.timeline.max()])
    )
    ax.set_xlim(0, max_time * 1.05)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y * 100)}"))
    ax.legend(["Positive", "Negative"], frameon=False, loc="upper right")

    p_text = (
        "p < 0.001"
        if logrank_results.p_value < 0.001
        else f"p = {logrank_results.p_value:.3f}"
    )
    ax.text(
        0.95,
        0.75,
        p_text,
        transform=ax.transAxes,
        fontsize=12,
        ha="right",
        va="top",
    )

    save_plot(outpath)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, outpath: str | Path) -> None:
    """Plot a correlation heatmap."""
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="YlOrBr",
        square=True,
        cbar_kws={"label": "Correlation"},
        vmin=-1,
        vmax=1,
    )
    new_labels = [label.replace("_", " ").capitalize() for label in corr_matrix.columns]
    ax.set_xticklabels(new_labels, rotation=45, ha="right")
    ax.set_yticklabels(new_labels, rotation=0)

    cbar = ax.collections[0].colorbar if ax.collections else None
    if cbar:
        cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        cbar.set_ticklabels(["-1.0", "-0.5", "0.0", "0.5", "1.0"])
    else:
        log.warning("No colorbar found for correlation heatmap")

    save_plot(outpath)


def plot_individual_trace(
    seq: list[float] | np.ndarray,
    time_vector: list[float] | np.ndarray,
    outpath: str | Path,
    peak_idx: int | None = None,
) -> None:
    """Plot one subject trace with an optional peak marker."""
    plt.figure(figsize=(6, 3))
    plt.plot(time_vector, seq, color="green", lw=1.5)

    if peak_idx is not None:
        plt.plot(
            time_vector[peak_idx],
            seq[peak_idx],
            marker="*",
            color="red",
            markersize=8,
        )

    plt.axvline(0, color="purple", linestyle=":")
    plt.xlabel("Time (s)")
    plt.ylabel("z-score")

    save_plot(outpath)


def plot_trace_overview(
    sequences: NDArray[np.float64],
    labels: NDArray[np.int64],
    time_vector: NDArray[np.float64],
    peak_indices: list[int | None],
    outpath: str | Path,
    columns: int = 5,
) -> None:
    """Plot every subject trace in one class-coloured QC grid."""
    subject_count = len(sequences)
    row_count = int(np.ceil(subject_count / columns))
    figure, axes = plt.subplots(
        row_count,
        columns,
        figsize=(3.2 * columns, 2.3 * row_count),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    class_counts = {0: 0, 1: 0}

    for axis, sequence, label, peak_index in zip(
        axes.ravel(), sequences, labels, peak_indices
    ):
        numeric_label = int(label)
        class_counts[numeric_label] += 1
        class_name = "Positive" if numeric_label == 1 else "Negative"
        colour = "#c43c39" if numeric_label == 1 else "#3572b0"
        axis.plot(time_vector, sequence, color=colour, lw=1.0)
        axis.axvline(0, color="#6f42c1", linestyle=":", lw=0.9)
        if peak_index is not None:
            axis.plot(
                time_vector[peak_index],
                sequence[peak_index],
                marker="*",
                color="#f0a202",
                markersize=6,
            )
        axis.set_title(
            f"{class_name} {class_counts[numeric_label]:02d}", fontsize=9
        )
        axis.tick_params(labelsize=8)

    for axis in axes.ravel()[subject_count:]:
        axis.set_visible(False)

    figure.suptitle("Individual synthetic traces", fontsize=16)
    figure.supxlabel("Time (s)")
    figure.supylabel("z-score")
    figure.tight_layout()
    save_plot(outpath)
