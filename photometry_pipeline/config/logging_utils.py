from pathlib import Path
import logging


def setup_logging(
    logsdir: Path, debug: bool = False, timestamp: str | None = None
) -> Path:
    """
    Configure logging to both console and file.
    Returns the path to the log file.
    """
    log_level = logging.DEBUG if debug else logging.INFO

    logsdir.mkdir(parents=True, exist_ok=True)

    log_filename = (
        "pipeline.log" if timestamp is None else f"analysis_results_{timestamp}.log"
    )
    log_path = logsdir / log_filename

    root_logger = logging.getLogger()
    if root_logger.handlers:
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )

    return log_path
