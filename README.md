# Photometry Logistic Regression Pipeline

A reproducible Python pipeline for extracting event-aligned signal features,
evaluating a binary logistic-regression classifier, running supporting
statistics, and exporting publication-friendly tables and figures.

The repository is intended as a transparent small-sample analysis example. It
is not a clinical tool, and the bundled workbook is entirely synthetic.

## What the pipeline does

Given an Excel workbook containing one event-aligned trace per subject, the
pipeline:

1. finds the time column and derives the sampling interval and event index;
2. extracts AUC difference, maximum response, and duration-above-threshold;
3. evaluates an L1-regularised logistic regression with outer leave-one-out
   cross-validation (LOOCV) and fold-local hyperparameter tuning;
4. estimates classification significance with a label-permutation test;
5. runs Welch's t-tests, Kaplan-Meier analysis, and a log-rank test;
6. exports an Excel workbook, SVG figures, and a timestamped log.

## Quick start

Python 3.11 through 3.13 is supported. From the repository root, create and
activate a virtual environment.

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run a short analysis of the bundled synthetic data:

```bash
python main.py --permutations 10 --seed 42
```

Results are written below `outputs/`. For the normal 200-permutation run, use:

```bash
python main.py
```

## Synthetic example data

[`data/photometry_data.xlsx`](data/photometry_data.xlsx) contains deterministic
simulated traces for 12 positive-class and 18 negative-class subjects. It does
not contain real animal, participant, laboratory, or unpublished study data.

The classes overlap rather than differing only by peak size. Across subjects,
the generator varies response amplitude, latency, width, drift, and noise and
includes transient, broad, sustained long-tail, double-peak, biphasic, and late
response profiles. Positive traces are statistically more likely to have a
larger response, but individual negative and positive traces can overlap. These
deliberate differences make the workbook useful for exercising QC and the
complete software path; they are not evidence for a scientific conclusion.

Recreate the workbook from seed `2026`:

```bash
python scripts/generate_example_data.py
```

Generate a separate variant without replacing the bundled file:

```bash
python scripts/generate_example_data.py --seed 123 --output data/example_123.xlsx
```

## Input workbook contract

The `--data` argument accepts one `.xlsx` workbook with the following layout:

- **Sheet order defines the binary labels.** The first sheet is the positive
  class (`1`). Every remaining sheet is combined into the negative class (`0`).
  Sheet names themselves are not interpreted.
- **A header row must contain a time column.** The loader uses the first row
  containing a cell whose text includes `time`, case-insensitively. Descriptive
  rows may appear above it.
- **The time column contains seconds relative to the event.** The sample nearest
  `t = 0` is treated as event onset. Negative values are pre-event and positive
  values are post-event.
- **Every other column is one subject trace.** Signal cells must be numeric and
  each subject must have one value for every time point.
- **All sheets must use the same aligned time grid and row count.** The time
  vector is read from the first sheet and is used for every subject.
- **Both classes need enough subjects for tuning.** In practice, use at least
  three subjects per class; meaningful LOOCV inference generally requires more.

Minimal example:

| Time (s) | subject_01 | subject_02 |
|---:|---:|---:|
| -0.2 | 0.12 | -0.08 |
| -0.1 | 0.04 | 0.03 |
| 0.0 | 0.20 | 0.11 |
| 0.1 | 0.45 | 0.18 |

Run the pipeline on another workbook:

```bash
python main.py --data path/to/recordings.xlsx
```

## Command-line interface

Show every option and its current default:

```bash
python main.py --help
```

Common options:

| Option | Purpose |
|---|---|
| `--data PATH` | Input `.xlsx` workbook |
| `--permutations N` | Number of label permutations |
| `--strict-permutations` | Retune the model inside every permutation fold |
| `--seed N` | Permutation random seed |
| `--model-seed N` | Estimator and inner-CV random seed |
| `--duration-threshold F` | Fraction of peak used for response duration |
| `--sample-interval S` | Override the interval derived from the time vector |
| `--qc-traces` | Export one SVG per subject and a combined trace overview |
| `--debug` | Enable debug-level logging |

Feature and selection parameters are also configurable with `--auc-window`,
`--savgol-window`, `--savgol-polyorder`, `--peak-search`,
`--peak-prominence`, `--peak-similarity`, `--correlation-threshold`, and
`--feature-frequency`.

Output locations default to:

| Option | Default |
|---|---|
| `--outdir` | `outputs` |
| `--figdir` | `outputs/figures` |
| `--exportdir` | `outputs/data_export` |
| `--logsdir` | `outputs/logs` |

## Outputs

Each run creates:

- `outputs/data_export/analysis_results_<timestamp>.xlsx`
- `outputs/figures/<timestamp>/*.svg`
- `outputs/logs/analysis_results_<timestamp>.log`

With `--qc-traces`, the timestamped figure directory also contains an
`individual_traces/` folder with one SVG per subject and `trace_overview.svg`,
a class-coloured collage of every trace and its detected peak.

The workbook includes confusion matrices, classification metrics, feature
selection frequency, final-model coefficients, ROC data, the raw permutation
distribution, a permutation-test summary, extracted features, group statistics,
survival data, correlations, thresholds, and group signal summaries.

The `Permutation Test Summary` sheet reports:

- observed held-out balanced accuracy;
- the corrected permutation p-value;
- the number of permutations;
- the number of permuted scores at least as large as the observed score.

## Validation and permutation testing

Each subject is held out once by outer LOOCV. Correlation-based feature removal
and regularisation tuning occur within the corresponding training fold. The
reported balanced accuracy is calculated once from all held-out predictions.

The Monte Carlo permutation p-value uses the finite-sample plus-one correction:

```text
p = (exceedances + 1) / (permutations + 1)
```

Consequently, zero exceedances among 200 permutations is reported as
`1 / 201 = 0.004975`, not zero and not `< 0.001`.

The default fast permutation mode reuses the feature sets and regularisation
values selected during the observed outer folds. This is useful for exploratory
runs but is an approximation. `--strict-permutations` repeats selection and
tuning under each permuted label assignment and is the preferred confirmatory
mode, at substantially higher computational cost.

The final fitted model and its coefficients are descriptive deployment
artifacts trained on all available subjects. Performance claims come from the
held-out LOOCV predictions, not from that final fit.

## Python API

The package modules can be used directly:

```python
from functools import partial

from photometry_pipeline.data_loader import load_data
from photometry_pipeline.features import FEATURE_NAMES, extract_custom_features
from photometry_pipeline.model import run_loocv_pipeline

sequences, labels, time_vector = load_data("data/photometry_data.xlsx")
extractor = partial(extract_custom_features, time_vector=time_vector)

results = run_loocv_pipeline(
    sequences,
    labels,
    extractor,
    FEATURE_NAMES,
    n_permutations=200,
    random_seed=42,
)

print(results.mean_balanced_accuracy)
print(results.permutation_p_value)
print(results.final_features)
```

`run_loocv_pipeline` returns a typed `ModelResults` dataclass.

## Docker (optional)

Docker is an optional alternative to managing a local Python environment.
Build the image from the repository root:

```bash
docker build -t photometry-logistic-regression-pipeline .
```

Run the bundled example and persist its outputs on macOS or Linux:

```bash
mkdir -p outputs
docker run --rm \
  --mount type=bind,source="$(pwd)/outputs",target=/app/outputs \
  photometry-logistic-regression-pipeline
```

Windows PowerShell equivalent:

```powershell
New-Item -ItemType Directory -Force outputs | Out-Null
docker run --rm `
  --mount "type=bind,source=$($PWD.Path)\outputs,target=/app/outputs" `
  photometry-logistic-regression-pipeline
```

For a custom workbook, mount its directory read-only:

```bash
docker run --rm \
  --mount type=bind,source="$(pwd)/my_data",target=/input,readonly \
  --mount type=bind,source="$(pwd)/outputs",target=/app/outputs \
  photometry-logistic-regression-pipeline --data /input/recordings.xlsx
```

Append any normal CLI option after the image name. The Docker image has not
been published to a registry; it is built locally from this repository.

## Development

Install the development dependencies and run the same checks used by CI:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m mypy
```

CI runs these checks on Python 3.11, 3.12, and 3.13.

Project structure:

```text
.
|-- .github/workflows/ci.yml
|-- data/photometry_data.xlsx
|-- scripts/generate_example_data.py
|-- photometry_pipeline/
|   |-- cli.py
|   |-- data_loader.py
|   |-- features.py
|   |-- model.py
|   |-- model_validation.py
|   |-- plots.py
|   |-- results_postprocess.py
|   |-- runner.py
|   `-- stats.py
|-- tests/
|-- Dockerfile
|-- LICENSE
|-- main.py
`-- pyproject.toml
```

## Limitations

- The pipeline is binary: the first sheet is positive and all others are
  combined as negative.
- Workbook validation is intentionally lightweight; malformed, unequal-length,
  or heavily missing traces may fail during loading or feature extraction.
- LOOCV can have high variance on very small datasets. Report uncertainty and
  avoid treating a single accuracy or p-value as definitive.
- The fast permutation mode is approximate; use strict mode for confirmatory
  inference.
- The final model is not externally validated and should not be assumed to
  generalise to a different acquisition system, cohort, or preprocessing path.
- Statistical and scientific interpretation requires domain review.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
