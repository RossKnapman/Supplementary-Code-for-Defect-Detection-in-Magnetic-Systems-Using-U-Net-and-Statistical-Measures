#!/usr/bin/env bash
set -e

# Initialize conda and activate the documented project environment.
# Override CONDA_ENV_NAME if you intentionally use a different environment.
CONDA_ENV_NAME="${CONDA_ENV_NAME:-automated-defect-detection}"
. "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"

SIM_DIR=$(python - << 'PY'
from GenerateData import config
print(config.SIMULATIONS_DIRECTORY)
PY
)

mkdir -p "$SIM_DIR"

cd GenerateData
python GenerateData.py
./Run.sh
python CalculateMeasures.py

cd ../U-Net
python compute_norm_stats.py
python U-Net.py

cd AnalyseTrainingResults
python ManuscriptFigure2_PredictionOverview.py
python ManuscriptFigure3_DiceScoreOverview.py
python SupportingFigure_TrainingCurves.py
python SupportingFigure_PredictionMosaics.py
