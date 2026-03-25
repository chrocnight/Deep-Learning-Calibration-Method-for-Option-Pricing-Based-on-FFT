# Project Overview

This repository contains code and notebooks for option pricing and strategy backtesting with deep learning models (CNN+RNN and Residual ConvLSTM), alongside data preparation utilities and result artifacts.

## Project Snapshot

The current workspace snapshot contains (approx.):

- Total files: 121
- Notebooks: 22 (`.ipynb`)
- Python scripts/modules: 11 (`.py`)
- Datasets / exports: 19 (`.csv`)
- Torch artifacts: 18 (`.pt`)
- Metadata/config: 14 (`.json`)

All previously Chinese-named files were renamed to English, and notebooks under `main/` were scanned to avoid storing absolute local Windows paths in sources/outputs.

## Repository Structure

- `core/`
  - Data preprocessing and model definitions.
  - Contains notebooks used to derive/validate model components.
  - `core/pyVersion/` provides Python module equivalents used by notebooks.

- `data/`
  - Input datasets, intermediate CSVs, and documentation.
  - `data/torch_data/` contains serialized PyTorch tensors (`*.pt`) and scalers/session metadata (`*.json`).

- `main/`
  - Main training, evaluation, plotting, and strategy/backtest notebooks/scripts.
  - Key artifacts include checkpoints, training results, figures, and exported CSV summaries.
  - Subfolders:
    - `main/checkpoints/`: saved model weights/optimizers.
    - `main/training_results/`: training logs / best models.
    - `main/results/`: exported result tables (e.g., transaction-cost sensitivity CSVs).
    - `main/figures/`: generated plots.

- `scripts/`
  - Helper scripts for building tables and maintaining notebooks (e.g., scan/sanitize notebooks for Chinese text and absolute local paths).

## Key Entry Points

- Training / evaluation notebooks:
  - `main/main_convlstm.ipynb`
  - `main/main_CNN_RNN.ipynb`

- Plotting / backtest notebooks:
  - `main/convlstm_plots.ipynb`
  - `main/cnnrnn_plots.ipynb`
  - `main/strategies_comparison.ipynb`
  - `main/strategies_curves_comparison.ipynb`

- Strategy plotting utilities:
  - `main/strategies_plots.py`

- Metadata utilities (strict sliding-window alignment):
  - `main/test_metadata_utils.py`

## Quickstart (Typical Workflow)

This project is notebook-driven. A typical flow is:

1. Prepare or inspect data in `data/` and `data/torch_data/`.
2. Run training notebooks.
3. Run plotting/backtest notebooks to generate figures and CSV summaries.

Suggested starting points:

- Residual ConvLSTM training/evaluation: `main/main_convlstm.ipynb`
- CNN+RNN training/evaluation: `main/main_CNN_RNN.ipynb`
- Plots/backtests: `main/convlstm_plots.ipynb`, `main/strategies_comparison.ipynb`

## Key Files (Curated)

If you want a quick file-name oriented overview (without listing every generated artifact):

- Core/model definitions: `core/models_CNN_RNN.py`
- Notebook-equivalent utilities (Python): `core/pyVersion/functions.py`
- Plotting/backtest utilities: `main/strategies_plots.py`
- Metadata utilities: `main/test_metadata_utils.py`
- Table/metric generation scripts:
  - `main/make_tableX_anatomy_rmse.py`
  - `scripts/make_table1_summary_stats.py`
- Notebook maintenance helpers (scan/sanitize): `scripts/`





