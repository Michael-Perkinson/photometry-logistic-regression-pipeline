"""Command-line entry point for the photometry analysis pipeline."""

import logging
import warnings

from photometry_pipeline.cli import parse_args
from photometry_pipeline.runner import run_pipeline

warnings.filterwarnings(
    "ignore",
    message=".*y_pred.*not in y_true.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*single label.*",
    category=UserWarning,
)


def main() -> None:
    """Parse command-line arguments and run the configured analysis."""
    run_pipeline(parse_args())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        logging.exception("Pipeline crashed with error: %s", error)
        raise
