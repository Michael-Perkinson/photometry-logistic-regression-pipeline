from pathlib import Path
from typing import Optional


def prepare_output_dirs(
    base_figdir: Path, args, timestamp: str
) -> tuple[Path, Optional[Path]]:
    """
    Ensure all output directories exist.
    Returns (run_figdir, qc_figdir).
    """
    run_figdir = base_figdir / timestamp
    qc_figdir = run_figdir / "individual_traces" if args.qc_traces else None

    dirs = [args.outdir, base_figdir, args.exportdir, args.logsdir, run_figdir]
    if qc_figdir:
        dirs.append(qc_figdir)

    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    return run_figdir, qc_figdir
