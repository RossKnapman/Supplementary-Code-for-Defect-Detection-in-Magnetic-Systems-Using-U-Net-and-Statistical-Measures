"""
Central configuration shared across scripts.

Defines dataset split fractions and fixed training hyperparameters so all
training / analysis / evaluation scripts use a single source of truth.
Import these constants as:

from UNetImports.config import TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
from UNetImports.config import EPOCHS, LEARNING_RATE, USE_DROPOUT, DROPOUT_P
"""

# Deterministic dataset splits (sum must equal 1.0)
TRAINING_SPLIT = 0.7
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15

# Fixed training hyperparameters used throughout the publication pipeline.
EPOCHS = 500
LEARNING_RATE = 1e-4
USE_DROPOUT = True
DROPOUT_P = 0.1
