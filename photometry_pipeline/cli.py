"""Command-line interface definition for the photometry pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from photometry_pipeline.config import defaults


def _add_path_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data",
        type=Path,
        default=defaults.DEFAULT_DATA_PATH,
        help="Path to Excel data file (default: %(default)s)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=defaults.DEFAULT_OUTPUT_DIR,
        help="Directory for all exported results (default: %(default)s)",
    )
    parser.add_argument(
        "--figdir",
        type=Path,
        default=defaults.DEFAULT_FIGURES_DIR,
        help="Directory for saving figures (default: %(default)s)",
    )
    parser.add_argument(
        "--exportdir",
        type=Path,
        default=defaults.DEFAULT_DATA_EXPORT_DIR,
        help="Directory for saving data exports (default: %(default)s)",
    )
    parser.add_argument(
        "--logsdir",
        type=Path,
        default=defaults.DEFAULT_LOGS_DIR,
        help="Directory for saving log files per run (default: %(default)s)",
    )


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--permutations",
        type=int,
        default=defaults.DEFAULT_N_PERMUTATIONS,
        help="Number of permutations for significance testing (default: %(default)s)",
    )
    parser.add_argument(
        "--qc-traces",
        action="store_true",
        help="Export individual QC traces for each subject (default: off)",
    )
    parser.add_argument(
        "--strict-permutations",
        action="store_true",
        help="Retune inside each permutation fold (slower, closer null mirroring)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible permutation testing (default: %(default)s)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging (default: INFO level)",
    )


def _add_analysis_arguments(parser: argparse.ArgumentParser) -> None:
    analysis = parser.add_argument_group(
        "analysis parameters",
        "Override the analysis defaults. Sampling interval and event onset are "
        "otherwise read from the data's time vector (event = t = 0).",
    )
    analysis.add_argument(
        "--sample-interval",
        type=float,
        default=None,
        help="Seconds per sample; overrides the value derived from the time vector",
    )
    analysis.add_argument(
        "--auc-window",
        type=float,
        default=defaults.DEFAULT_AUC_WINDOW_S,
        help="Seconds pre/post event for AUC difference (default: %(default)s)",
    )
    analysis.add_argument(
        "--duration-threshold",
        type=float,
        default=defaults.DEFAULT_DURATION_THRESHOLD_FRAC,
        help="Fraction of peak for duration-above-threshold (default: %(default)s)",
    )
    analysis.add_argument(
        "--savgol-window",
        type=int,
        default=defaults.DEFAULT_SAVGOL_WINDOW,
        help="Savitzky-Golay window length in samples (default: %(default)s)",
    )
    analysis.add_argument(
        "--savgol-polyorder",
        type=int,
        default=defaults.DEFAULT_SAVGOL_POLYORDER,
        help="Savitzky-Golay polynomial order (default: %(default)s)",
    )
    analysis.add_argument(
        "--peak-search",
        type=float,
        default=defaults.DEFAULT_PEAK_SEARCH_S,
        help="Seconds after event to search for initial peak (default: %(default)s)",
    )
    analysis.add_argument(
        "--peak-prominence",
        type=float,
        default=defaults.DEFAULT_PEAK_PROMINENCE,
        help="Minimum prominence for peak detection (default: %(default)s)",
    )
    analysis.add_argument(
        "--peak-similarity",
        type=float,
        default=defaults.DEFAULT_PEAK_SIMILARITY,
        help="Keep peaks within this fraction of the tallest (default: %(default)s)",
    )
    analysis.add_argument(
        "--correlation-threshold",
        type=float,
        default=defaults.DEFAULT_CORRELATION_THRESHOLD,
        help="Drop features correlated above this value (default: %(default)s)",
    )
    analysis.add_argument(
        "--feature-frequency",
        type=float,
        default=defaults.DEFAULT_FEATURE_FREQUENCY,
        help="Keep features in >= this fraction of folds (default: %(default)s)",
    )
    analysis.add_argument(
        "--model-seed",
        type=int,
        default=defaults.DEFAULT_MODEL_RANDOM_STATE,
        help="Random seed for estimator/inner-CV determinism (default: %(default)s)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the complete command-line parser."""
    parser = argparse.ArgumentParser(description="Run photometry analysis pipeline")
    _add_path_arguments(parser)
    _add_run_arguments(parser)
    _add_analysis_arguments(parser)
    return parser


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments, optionally from an explicit sequence."""
    return build_parser().parse_args(args)
