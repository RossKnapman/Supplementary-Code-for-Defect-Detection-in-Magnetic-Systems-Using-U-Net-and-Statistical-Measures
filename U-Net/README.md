# U-Net

This directory contains the U-Net training code and analysis scripts.

## Entry Points

- `U-Net.py` is the main training script used in the manuscript workflow.
- `compute_norm_stats.py` computes the normalization statistics used by training
  and downstream analysis.
- `AnalyseTrainingResults/` contains scripts for plotting manuscript and
  supporting figures from trained models and processed data.

## Support Code

- `UNetImports/architecture.py` defines the U-Net architecture.
- `UNetImports/data.py` defines dataset loading, splitting, and normalization.
- `UNetImports/train.py` contains the training loop.
- `UNetImports/config.py` stores shared training settings such as split fractions,
  epoch count, learning rate, and dropout settings. For manuscript-style runs,
  leave these settings unchanged.

## Generated Outputs

Training writes TensorBoard logs under `U-Net/runs/` and model checkpoints under
`models/` inside the configured `SIMULATIONS_DIRECTORY`. These outputs can be
large and are not intended to be committed to the repository.
