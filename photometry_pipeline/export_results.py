"""
Export utilities for the photometry pipeline.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def _sanitize_sheet_name(name: str) -> str:
    """Ensure Excel sheet name is valid (max 31 chars, no forbidden characters)."""
    invalid_chars = ["[", "]", ":", "*", "?", "/", "\\"]
    for ch in invalid_chars:
        name = name.replace(ch, "_")
    return name[:31]  # Excel limit


def export_all_results(output_path: str, results: dict) -> None:
    """Export full pipeline results into Excel workbook."""
    exported = []
    skipped = []

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in results.items():
            safe_name = _sanitize_sheet_name(sheet_name)

            if not isinstance(df, pd.DataFrame) or df.empty:
                skipped.append(safe_name)
                continue

            df.to_excel(writer, sheet_name=safe_name, index=False)
            exported.append(safe_name)

    if exported:
        log.info("Exported sheets: %s", ", ".join(exported))
    if skipped:
        log.info("Skipped sheets: %s", ", ".join(skipped))
    log.info("All results saved to %s", output_path)
