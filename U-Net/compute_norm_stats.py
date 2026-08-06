#!/usr/bin/env python3
"""
Precompute and save normalization stats (mean/std) computed from the noise-free
training cases for each measure/component combination.

This script is intended to be run from the U-Net/ directory (RunAll.sh will
call it from there). It will write files named:
    {SIM_DIR}/normstats_{measure}_{component}.npz

If a stats file already exists it will be left alone (but the script will still
report it). If a file is missing it will be computed using the same deterministic
splitting logic used in training.
"""
import os
import sys
import traceback

# Ensure this script's directory (U-Net) is on sys.path so 'UNetImports' is importable.
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from UNetImports import data
from GenerateData.config import SIMULATIONS_DIRECTORY as DEFAULT_SIM_DIR

SIM_DIR = os.environ.get("SIMULATIONS_DIRECTORY", DEFAULT_SIM_DIR)

MEASURES = ["mean", "std", "latententropy"]
COMPONENTS = ["Mx", "Mz"]

# Use centralized split config to ensure uniform train/val/test fractions across scripts.
from UNetImports.config import TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT

def main():
    print(f"[INFO] Precomputing normalization stats into: {SIM_DIR}")
    os.makedirs(SIM_DIR, exist_ok=True)

    for measure in MEASURES:
        for comp in COMPONENTS:
            stats_path = data.get_norm_stats_path(SIM_DIR, measure, comp)
            if os.path.exists(stats_path):
                print(f"[SKIP] stats file exists: {stats_path}")
                continue

            try:
                mean, std = data.save_train_normalization_stats(
                    SIM_DIR, measure, comp,
                    TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
                )
                print(f"[OK] Saved stats for {measure}-{comp} -> {stats_path} (mean={mean:.6g}, std={std:.6g})")
            except Exception as e:
                print(f"[ERROR] Failed to compute/save stats for {measure}-{comp}: {e}")
                traceback.print_exc()

    print("[INFO] Precompute script finished.")

if __name__ == "__main__":
    main()
