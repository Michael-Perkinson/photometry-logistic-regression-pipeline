"""
Data loading utilities for the photometry pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _read_sheet(xls: pd.ExcelFile, sheet_name: Any) -> pd.DataFrame:
    """Read an Excel sheet, find the header row, and return the data body."""
    df = pd.read_excel(xls, sheet_name=sheet_name, header=None)

    header_row_idx: int | None = None
    for i, row in df.iterrows():
        if any(
            isinstance(cell, str) and "time" in cell.lower()
            for cell in row
            if pd.notna(cell)
        ):
            header_row_idx = int(i)
            break

    if header_row_idx is None:
        raise ValueError(f"No header row with 'time' found in sheet {sheet_name}")

    df.columns = df.iloc[header_row_idx].tolist()
    return df.iloc[header_row_idx + 1 :].reset_index(drop=True)


def load_and_flatten_data(
    xls: pd.ExcelFile, sheet_name: str | int, label: int
) -> tuple[np.ndarray, np.ndarray]:
    """Load one sheet and flatten subject signals into a 2D array."""
    df = _read_sheet(xls, sheet_name)

    time_cols = [col for col in df.columns if "time" in str(col).lower()]
    if not time_cols:
        raise ValueError(f"No time column found in sheet {sheet_name}")

    subject_df = df.drop(columns=time_cols[0]).apply(pd.to_numeric, errors="coerce")
    if subject_df.shape[1] == 0:
        raise ValueError(f"No signal columns found in sheet {sheet_name}")

    sequences = subject_df.to_numpy().T
    labels = np.full(sequences.shape[0], label, dtype=int)

    log.info(
        "Loaded sheet '%s' -> %d subjects (label=%d)",
        sheet_name,
        sequences.shape[0],
        label,
    )

    return sequences, labels


def load_time(xls: pd.ExcelFile) -> np.ndarray:
    """Extract the time vector from the first sheet."""
    df = _read_sheet(xls, sheet_name=0)

    time_cols = [col for col in df.columns if "time" in str(col).lower()]
    time_series = df[time_cols[0]] if time_cols else df.iloc[:, 0]
    return pd.to_numeric(time_series, errors="coerce").dropna().to_numpy()


def load_data(file_path: str | Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load photometry data from Excel.

    Convention:
    - First sheet = label 1 (positive class)
    - All other sheets = label 0 (negative class)
    """
    log.info("Loading data from %s", file_path)
    xls = pd.ExcelFile(file_path)
    time_vector = load_time(xls)

    all_sequences, all_labels = [], []
    for i, sheet_name in enumerate(xls.sheet_names):
        label = 1 if i == 0 else 0
        sequences, labels = load_and_flatten_data(xls, sheet_name, label)
        all_sequences.append(sequences)
        all_labels.append(labels)

    stacked_sequences = np.vstack(all_sequences)
    stacked_labels = np.hstack(all_labels)

    log.info(
        "Finished loading: %d total subjects (%d positive, %d negative)",
        stacked_sequences.shape[0],
        np.sum(stacked_labels == 1),
        np.sum(stacked_labels == 0),
    )

    return stacked_sequences, stacked_labels, time_vector
