# Analyse Training Results

Code to plot the manuscript figures, supporting training curves, and example
inference mosaics on the test data.

All plotting scripts write outputs under the repository-level `Figures/`
directory so the generated publication figures are collected in one place,
independent of the current working directory.

## Scripts

- `ManuscriptFigure2_PredictionOverview.py` generates the manuscript prediction
  overview figure.
- `ManuscriptFigure3_DiceScoreOverview.py` generates the manuscript Dice-score
  overview figure.
- `SupportingFigure_TrainingCurves.py` generates supporting training-curve
  figures.
- `SupportingFigure_PredictionMosaics.py` generates supporting prediction mosaic
  figures.

These scripts are part of the manuscript/supporting-figure workflow and are run
by the top-level `RunAll.sh` script after data generation, measure calculation,
and model training are complete.
