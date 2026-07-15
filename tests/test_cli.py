from pathlib import Path

from photometry_pipeline.cli import parse_args
from photometry_pipeline.config import defaults


def test_cli_defaults_match_central_configuration():
    args = parse_args([])

    assert args.data == defaults.DEFAULT_DATA_PATH
    assert args.outdir == defaults.DEFAULT_OUTPUT_DIR
    assert args.permutations == defaults.DEFAULT_N_PERMUTATIONS
    assert args.duration_threshold == defaults.DEFAULT_DURATION_THRESHOLD_FRAC


def test_cli_accepts_common_overrides():
    args = parse_args(
        [
            "--data",
            "custom.xlsx",
            "--permutations",
            "10",
            "--duration-threshold",
            "0.3",
            "--strict-permutations",
        ]
    )

    assert args.data == Path("custom.xlsx")
    assert args.permutations == 10
    assert args.duration_threshold == 0.3
    assert args.strict_permutations is True
