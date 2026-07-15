"""End-to-end orchestration for a configured photometry analysis run."""

from __future__ import annotations

import argparse
import datetime
import functools
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from photometry_pipeline import (
    data_loader,
    export_results,
    features,
    model,
    plots,
    results_postprocess,
    stats,
)
from photometry_pipeline.config.folders import prepare_output_dirs
from photometry_pipeline.config.logging_utils import setup_logging

log = logging.getLogger(__name__)


def _build_feature_extractor(
    args: argparse.Namespace, time_vector: NDArray[np.float64]
) -> Callable[..., Any]:
    """Bind one run's feature settings to the shared extractor."""
    return functools.partial(
        features.extract_custom_features,
        time_vector=time_vector,
        sample_interval=args.sample_interval,
        auc_window_s=args.auc_window,
        duration_threshold_frac=args.duration_threshold,
        savgol_window=args.savgol_window,
        savgol_polyorder=args.savgol_polyorder,
        search_duration_s=args.peak_search,
        peak_prominence=args.peak_prominence,
        peak_similarity=args.peak_similarity,
    )


def _generate_summary_plots(
    run_figdir: Path,
    time_vector: NDArray[np.float64],
    labels: NDArray[np.int64],
    ml_results: dict[str, Any],
    stats_results: dict[str, Any],
) -> None:
    """Generate the standard set of analysis figures."""
    plots.plot_group_means(
        time_vector,
        stats_results["positive_mean"],
        stats_results["positive_sem"],
        stats_results["negative_mean"],
        stats_results["negative_sem"],
        stats_results["positive_threshold"],
        stats_results["negative_threshold"],
        positive_n=int((labels == 1).sum()),
        negative_n=int((labels == 0).sum()),
        outpath=run_figdir / "group_means.svg",
    )
    plots.plot_survival(
        stats_results["kmf_positive"],
        stats_results["kmf_negative"],
        stats_results["logrank"],
        run_figdir / "survival.svg",
    )
    plots.plot_roc(ml_results["roc_df"], run_figdir / "roc_curve.svg")
    feature_correlations = stats_results["features_df"].drop(columns="label").corr()
    plots.plot_correlation_heatmap(
        feature_correlations.abs(), run_figdir / "feature_correlation.svg"
    )
    plots.plot_permutation_hist(
        ml_results["permutation_df"]["Permuted Balanced Accuracy"],
        ml_results["real_accuracy_df"]["Real Balanced Accuracy"].iloc[0],
        run_figdir / "permutation_hist.svg",
    )
    plots.plot_confusion_matrix_percent(
        ml_results["conf_matrix_percent"], run_figdir / "confusion_matrix.svg"
    )


def _export_qc_traces(
    qc_figdir: Path,
    sequences: NDArray[np.float64],
    labels: NDArray[np.int64],
    time_vector: NDArray[np.float64],
    args: argparse.Namespace,
) -> None:
    """Export individual subject plots and a combined diagnostic grid."""
    event_index = features.event_index_from_time(time_vector)
    sample_interval = args.sample_interval or features.sample_interval_from_time(
        time_vector
    )
    peak_indices: list[int | None] = []
    for index, sequence in enumerate(sequences, start=1):
        peak_index, _ = features.detect_initial_peak(
            sequence,
            event_index,
            sample_interval=sample_interval,
            search_duration_s=args.peak_search,
            similarity_threshold=args.peak_similarity,
            prominence=args.peak_prominence,
            savgol_window=args.savgol_window,
            savgol_polyorder=args.savgol_polyorder,
        )
        peak_indices.append(peak_index)
        plots.plot_individual_trace(
            seq=sequence,
            time_vector=time_vector,
            outpath=qc_figdir / f"trace_subject{index:02d}.svg",
            peak_idx=peak_index,
        )

    plots.plot_trace_overview(
        sequences,
        labels,
        time_vector,
        peak_indices,
        qc_figdir / "trace_overview.svg",
    )


def run_pipeline(args: argparse.Namespace) -> Path:
    """Run the complete analysis and return the exported workbook path."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    run_figdir, qc_figdir = prepare_output_dirs(args.figdir, args, timestamp)
    log_file = setup_logging(args.logsdir, debug=args.debug, timestamp=timestamp)

    log.info(
        "Output directories ready (outdir=%s, figdir=%s, exportdir=%s, logs=%s)",
        args.outdir,
        run_figdir,
        args.exportdir,
        args.logsdir,
    )
    log.info("Logging to %s", log_file)

    log.info("Loading data from %s", args.data)
    sequences, labels, time_vector = data_loader.load_data(args.data)
    log.info("Loaded %d sequences", len(sequences))
    feature_extractor = _build_feature_extractor(args, time_vector)

    log.info("Running LOOCV classification pipeline")
    raw_model_results = model.run_loocv_pipeline(
        sequences,
        labels,
        feature_extractor,
        features.FEATURE_NAMES,
        n_permutations=args.permutations,
        retune_permutations=args.strict_permutations,
        random_seed=args.seed,
        correlation_threshold=args.correlation_threshold,
        feature_frequency=args.feature_frequency,
        model_random_state=args.model_seed,
    )
    ml_results = results_postprocess.postprocess_ml_results(raw_model_results)

    log.info("Running statistical analyses")
    stats_results = stats.run_all_stats(
        sequences,
        labels,
        time_vector,
        feature_extractor,
        features.FEATURE_NAMES,
        threshold_frac=args.duration_threshold,
    )

    log.info("Generating plots")
    _generate_summary_plots(
        run_figdir, time_vector, labels, ml_results, stats_results
    )
    log.info("Plots saved to %s", run_figdir)

    if qc_figdir is not None:
        log.info("Exporting individual QC traces")
        _export_qc_traces(qc_figdir, sequences, labels, time_vector, args)
        log.info("QC trace export complete in %s", qc_figdir)

    output_file = args.exportdir / f"analysis_results_{timestamp}.xlsx"
    export_payload = results_postprocess.build_exportable_results(
        ml_results, stats_results
    )
    log.info("Exporting results to %s", output_file)
    export_results.export_all_results(output_file, export_payload)
    log.info("Export complete")
    return output_file
