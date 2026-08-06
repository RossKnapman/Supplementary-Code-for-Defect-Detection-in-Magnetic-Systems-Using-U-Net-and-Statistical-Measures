# Generate Data

The code in this directory generates the artificial micromagnetic data on which
the U-Net is trained.

## Entry Points

The following scripts are part of the manuscript data-generation workflow:

- `GenerateData.py` generates the MuMax3 simulation scripts for each simulation,
  randomly placing the defects.
- `Run.sh` runs the `.mx3` files produced by `GenerateData.py` using MuMax3.
- `CalculateMeasures.py` calculates the temporal mean, temporal standard
  deviation, and latent entropy for each simulation over time, outputting a 2D
  array for each measure. It also introduces artificial noise for the noisy-data
  experiments.

These files are support modules used by the entry points:

- `Utils.py` contains miscellaneous helper functions, including the algorithm to
  randomly create the defects and OVF-loading utilities.
- `LatentMeasuresFunctions.py` contains the code necessary for computing latent
  entropy, called by `CalculateMeasures.py`.
- `Sim.mx3.template` contains the base MuMax3 script, which is expanded with the
  exact impurity landscape when `GenerateData.py` is run.

## Configuration

Data-generation and measure-calculation settings are collected in
`GenerateData/config.py`. This file defines the default `SIMULATIONS_DIRECTORY`,
simulation/material parameters, defect parameters, the latent-entropy bin
count (`N_BINS`), and the standardized noise levels (`NOISE_LEVELS`). The
simulation/output directory can also be overridden by
setting the `SIMULATIONS_DIRECTORY` environment variable before running the
pipeline.

## External Requirement

Running the simulations requires **MuMax3 3.11.1** installed separately and
available on `PATH` as `mumax3`. The script `Run.sh` expects to be able to call:

```bash
mumax3 simulation_file.mx3
```

## Stochastic Data Generation

The simulation-generation step intentionally uses random defect placement and
finite-temperature micromagnetic dynamics. `CalculateMeasures.py` also applies
synthetic noise when producing noisy measure maps. As a result, regenerating the
dataset from scratch produces a new stochastic realization of the same numerical
experiment rather than the exact realization used for the accepted manuscript
figures.

This behavior is intentional for the lightweight supplementary code release. The
large raw simulation output is not archived here; instead, the scripts provide
the recipe for regenerating equivalent data and reproducing the analysis
workflow. Small differences in representative images, trained networks, and Dice
scores are expected between independent full-pipeline runs.
