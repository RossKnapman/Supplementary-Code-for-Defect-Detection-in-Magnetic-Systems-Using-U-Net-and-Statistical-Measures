# Central configuration for data generation, measure calculation, and plotting defaults.
# Keep shared dataset and discretisation settings in one place.

import os
from pathlib import Path

# Single source of truth for the simulation data directory.
# Override via environment variable SIMULATIONS_DIRECTORY if needed.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIMULATIONS_DIRECTORY = os.environ.get(
    "SIMULATIONS_DIRECTORY",
    str(PROJECT_ROOT / "Simulations"),
)

# Simulation grid and material parameters used for the manuscript dataset.
NO_SIMULATIONS = 2048
GRID_SIZE = 128
CELL_SIZE_XY = 2e-9
CELL_SIZE_Z = 10e-9
EXCHANGE_STIFFNESS = 1e-11
ANISOTROPY_STRENGTH = 1.5e2
SATURATION_MAGNETISATION = 8.4e5
GILBERT_DAMPING = 0.01
TEMPERATURE = 300
SAVE_INTERVAL = 1e-11
RUN_TIME = 1e-9

# Defect-generation parameters.
NUM_DEFECTS = 4
DEFECT_CHARACTERISTIC_SIZE = 7

# Number of coarse discretisation bins used for latent-entropy calculations.
N_BINS = 5

# Standardized noise levels used across training and analysis.
# Keep this single source of truth and import as:
# from GenerateData.config import NOISE_LEVELS
NOISE_LEVELS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
