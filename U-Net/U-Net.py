import os
import torch

import sys
# Ensure project root is importable when running this script from the U-Net/ directory.
# This makes packages like `GenerateData` available regardless of current working dir.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from UNetImports import data, train


DEVICE = 'cuda'  # Manuscript workflow expects an NVIDIA GPU/CUDA environment.
from GenerateData.config import SIMULATIONS_DIRECTORY

# Use centralized config to ensure uniform train/val/test fractions and training settings across scripts.
from UNetImports.config import TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT, EPOCHS, LEARNING_RATE
from GenerateData.config import NOISE_LEVELS

# Resume from the latest checkpoint for a matching run configuration if available.
RESUME_LATEST = True

# Keep model checkpoints alongside simulations in the scratch directory to avoid filling the repo tree.
MODELS_DIRECTORY = os.path.join(SIMULATIONS_DIRECTORY, "models")
# Anchor TensorBoard logs under the U-Net/ directory regardless of current working dir.
TENSORBOARD_DIRECTORY = os.path.join(os.path.dirname(__file__), "runs")

measures   = ["mean", "std", "latententropy"]
components = ["Mx", "Mz"]

noise_types     = [None, "gaussian", "speckle"]
noise_variances = NOISE_LEVELS

os.makedirs(MODELS_DIRECTORY, exist_ok=True)


def _has_complete_run(run_name: str) -> bool:
    if not os.path.isdir(MODELS_DIRECTORY):
        return False
    prefix = f"{run_name}_"
    for name in os.listdir(MODELS_DIRECTORY):
        if not name.startswith(prefix):
            continue
        run_dir = os.path.join(MODELS_DIRECTORY, name)
        if not os.path.isdir(run_dir):
            continue
        if os.path.isfile(os.path.join(run_dir, "best.pt")) and os.path.isfile(
            os.path.join(run_dir, "final.pt")
        ):
            return True
    return False


def do_training(measure, component, noise_type, noise_variance=None, save_every=0):
    """Prepare dataloaders and call train.train_model with the provided options.

    Skips training when a complete checkpoint run (best.pt + final.pt) exists
    for the same parameter set.
    """
    run_name = f"{measure}_{component}"
    if noise_type is not None:
        run_name += f"_{noise_type}_{noise_variance}"

    if _has_complete_run(run_name):
        print(f"Skipping (already trained): {run_name}")
        return

    train_dl, validation_dl, test_dl = data.get_dataloaders(
        measure=measure,
        component=component,
        simulations_directory=SIMULATIONS_DIRECTORY,
        training_split=TRAINING_SPLIT,
        validation_split=VALIDATION_SPLIT,
        test_split=TEST_SPLIT,
        noise_type=noise_type,
        noise_variance=noise_variance,
    )

    model = train.train_model(
        train_dl=train_dl,
        validation_dl=validation_dl,
        epochs=EPOCHS,
        device=DEVICE,
        measure=measure,
        component=component,
        noise_type=noise_type,
        noise_variance=noise_variance,
        tensorboard_directory=TENSORBOARD_DIRECTORY,
        checkpoint_directory=MODELS_DIRECTORY,
        save_every=save_every,
        resume_latest=RESUME_LATEST,
    )


    # Cleanup
    del model, train_dl, validation_dl, test_dl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


if __name__ == "__main__":
    # Train each measure/component/noise configuration once using the fixed
    # training settings from UNetImports.config.

    for component in components:
        for measure in measures:
            for noise_type in noise_types:
                if noise_type is None:
                    noise_iter = [(None, None)]
                else:
                    noise_iter = [(noise_type, v) for v in noise_variances]

                for nt, nv in noise_iter:
                    print(f"\nComponent: {component}\tMeasure: {measure}\tNoise type: {nt}\tVar: {nv}")
                    print(f"Starting training: learning_rate={LEARNING_RATE}")
                    do_training(measure, component, nt, nv, save_every=0)
