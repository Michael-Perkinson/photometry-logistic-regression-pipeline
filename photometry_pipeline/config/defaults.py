"""
Default configuration for the photometry pipeline.

Everything a user might reasonably want to change lives here. Values that
describe the *acquisition* (sampling rate, event onset) are derived from the
data's time vector at run time; the constants below are only used as fallbacks
when a time vector is unavailable. The remaining values are analysis choices
that can be overridden on the command line (see ``main.py``).
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
# Default data input
DEFAULT_DATA_PATH = Path("data/photometry_data.xlsx")

# Base output directory
DEFAULT_OUTPUT_DIR = Path("outputs")

# Subdirectories under outputs
DEFAULT_FIGURES_DIR = DEFAULT_OUTPUT_DIR / "figures"
DEFAULT_DATA_EXPORT_DIR = DEFAULT_OUTPUT_DIR / "data_export"
DEFAULT_LOGS_DIR = DEFAULT_OUTPUT_DIR / "logs"

# --- Acquisition fallbacks -------------------------------------------------
# Seconds per sample. ``None`` means "derive from the time vector" (median of
# its successive differences). Only used if no time vector is supplied.
DEFAULT_SAMPLE_INTERVAL = 0.1

# --- Feature extraction ----------------------------------------------------
# Seconds before/after the event used for the AUC-difference feature.
DEFAULT_AUC_WINDOW_S = 30.0
# Duration-above-threshold is measured relative to this fraction of the peak
# response above baseline.
DEFAULT_DURATION_THRESHOLD_FRAC = 0.5

# Savitzky-Golay smoothing used during peak detection.
DEFAULT_SAVGOL_WINDOW = 11  # samples; capped to an odd value <= sequence length
DEFAULT_SAVGOL_POLYORDER = 3

# Initial-peak search, expressed in seconds so it is sampling-rate agnostic.
DEFAULT_PEAK_SEARCH_S = 10.0
DEFAULT_PEAK_REFINE_BACK_S = 1.0
DEFAULT_PEAK_REFINE_FWD_S = 5.0
DEFAULT_PEAK_PROMINENCE = 0.01
DEFAULT_PEAK_SIMILARITY = 0.95

# --- Model -----------------------------------------------------------------
# Number of permutations for significance testing.
DEFAULT_N_PERMUTATIONS = 200
# Drop one of any feature pair correlated above this absolute value.
DEFAULT_CORRELATION_THRESHOLD = 0.9
# Keep features selected in at least this fraction of outer folds.
DEFAULT_FEATURE_FREQUENCY = 0.5
# L1 regularisation search: np.logspace(low, high, num).
DEFAULT_C_GRID = (-3, 1, 10)
# Random seed for the estimator / inner-CV determinism (distinct from the
# permutation seed, which is exposed as ``--seed``).
DEFAULT_MODEL_RANDOM_STATE = 42
