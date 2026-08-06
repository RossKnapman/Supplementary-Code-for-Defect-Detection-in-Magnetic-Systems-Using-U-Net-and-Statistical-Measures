# Automated Defect Detection with U-Net

[![Paper](https://img.shields.io/badge/paper-APS%20Open%20Science-blue)](https://link.aps.org/doi/10.1103/czsp-gnmy)
[![arXiv](https://img.shields.io/badge/arXiv-2603.07542-b31b1b)](https://doi.org/10.48550/arXiv.2603.07542)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21809288.svg)](https://doi.org/10.5281/zenodo.21809288)

This repository contains the supplementary code for generating synthetic
micromagnetic data, computing temporal measures, training U-Net segmentation
models, and producing the manuscript figures for defect detection in magnetic
systems.

## Repository Structure

| Path | Status | Purpose |
| --- | --- | --- |
| `RunAll.sh` | Manuscript workflow entry point | Runs data generation, MuMax3 simulations, measure calculation, U-Net training, and plotting in sequence. |
| `GenerateData/GenerateData.py` | Manuscript pipeline | Generates MuMax3 `.mx3` simulation scripts with random defect regions. |
| `GenerateData/Run.sh` | Manuscript pipeline | Runs all generated `.mx3` files with MuMax3. |
| `GenerateData/CalculateMeasures.py` | Manuscript pipeline | Computes temporal mean, temporal standard deviation, and latent entropy maps, including noisy variants. |
| `GenerateData/config.py` | Configuration | Stores the simulation/output directory, simulation/material parameters, defect parameters, latent-entropy bin count, and standardized noise levels. |
| `U-Net/UNetImports/config.py` | Configuration | Stores U-Net split fractions and training hyperparameters. |
| `U-Net/compute_norm_stats.py` | Manuscript pipeline | Computes normalization statistics used by training and analysis. |
| `U-Net/U-Net.py` | Manuscript pipeline | Trains the U-Net models for the selected measure/component/noise combinations. |
| `U-Net/AnalyseTrainingResults/*.py` | Manuscript/supporting figures | Generates the manuscript figure panels and supporting prediction/training plots. |
| `GenerateData/Utils.py`, `GenerateData/LatentMeasuresFunctions.py`, `U-Net/UNetImports/` | Shared support code | Helper functions, latent-entropy routines, data loading, U-Net architecture, and training loop. |
| `Figures/` | Generated/tracked figure outputs | Location for manuscript and supporting figures. |

## Software Requirements

### Python Environment

Create the Python environment from the supplied conda file:

```bash
conda env create -f environment.yml
conda activate automated-defect-detection
```

The environment includes the Python packages used by the active scripts,
including PyTorch, torchmetrics, tensorboard, NumPy, matplotlib, seaborn,
scikit-image, discretisedfield, tqdm, and Pillow.

The conda environment must be created once before running `RunAll.sh`; the
script activates the existing environment but does not create it.

### External Non-Python Software

Raw simulation generation requires **MuMax3 3.11.1**. MuMax3 must be installed
separately and available on `PATH` as `mumax3`. The simulations require an
NVIDIA GPU/CUDA-capable system supported by MuMax3.

Useful version checks are:

```bash
mumax3 -version
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

## Data Location

The simulation/output directory is controlled by `GenerateData/config.py` and can
be overridden without editing the code:

```bash
export SIMULATIONS_DIRECTORY=/path/to/scratch/AutomatedDefectDetection
```

Use a scratch or large-storage location. Raw MuMax3 outputs and trained models
can be large and are not intended to live inside the Git repository.

## Configuration Files

Most user-adjustable settings are kept in two Python configuration files:

- `GenerateData/config.py` controls the simulation/output directory
  (`SIMULATIONS_DIRECTORY`), simulation/material parameters, defect parameters,
  the number of latent-entropy discretisation bins (`N_BINS`), and the
  standardized noise levels (`NOISE_LEVELS`).
  `SIMULATIONS_DIRECTORY` can also be overridden with the environment variable
  of the same name.
- `U-Net/UNetImports/config.py` controls U-Net training settings, including the
  train/validation/test split fractions, number of epochs, learning rate, and
  dropout settings.

For manuscript-style runs, leave these defaults unchanged except for
`SIMULATIONS_DIRECTORY`, which should usually point to a scratch or large-storage
location appropriate for the local system.

## Running the Full Workflow

From the repository root, run:

```bash
./RunAll.sh
```

This performs the following steps:

1. Generate MuMax3 input scripts in `SIMULATIONS_DIRECTORY`.
2. Run MuMax3 simulations.
3. Compute mean, standard-deviation, and latent-entropy measure maps.
4. Compute normalization statistics.
5. Train U-Net models.
6. Generate manuscript and supporting figures under `Figures/`.

The full workflow is computationally expensive because it includes 2048 MuMax3
simulations and multiple U-Net training runs.

## Note on Stochastic Reproducibility

The full data-generation and training workflow is stochastic by design: defect
placement, finite-temperature micromagnetic dynamics, synthetic noise, and neural
network training may vary between independent runs. Therefore, running the
complete pipeline from scratch is expected to generate a new realization of the
numerical experiment and may not reproduce the accepted manuscript figures
pixel-for-pixel or yield identical Dice scores.

The supplied scripts reproduce the manuscript analysis workflow and generate
manuscript-style figures from the processed results available to them. Freshly
generated data should be compared to the manuscript at the level of qualitative
trends and summary statistics rather than exact images. The full raw simulation
output is not included in this lightweight code release because it is large and
can be regenerated from the provided scripts.
