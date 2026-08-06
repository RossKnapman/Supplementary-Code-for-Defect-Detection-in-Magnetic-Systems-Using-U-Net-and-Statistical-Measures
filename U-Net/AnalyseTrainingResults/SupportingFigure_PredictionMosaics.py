import os
import sys
import torch
import torch.nn as nn
from torchmetrics.segmentation import DiceScore
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import discretisedfield as df

# Ensure U-Net package is importable when running from AnalyseTrainingResults.
# UNetImports/__init__.py will add the project root to sys.path so that
# top-level packages like GenerateData become importable.
THIS_DIR = os.path.dirname(__file__)
UNET_DIR = os.path.abspath(os.path.join(THIS_DIR, '..'))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, '..', '..'))
sys.path.insert(0, UNET_DIR)

from UNetImports import architecture, data
from UNetImports.config import USE_DROPOUT, DROPOUT_P
from GenerateData.config import NOISE_LEVELS, SIMULATIONS_DIRECTORY

DEVICE = torch.device('cuda')

OUT_DIR = os.path.join(PROJECT_ROOT, 'Figures', 'SupportingPredictionMosaics')
os.makedirs(OUT_DIR, exist_ok=True)

MODELS_DIRECTORY = os.path.join(SIMULATIONS_DIRECTORY, "models")

measures = ['mean', 'std', 'latententropy']
components = ['Mx', 'Mz']
noise_types = [None, 'gaussian', 'speckle']
noise_levels = NOISE_LEVELS

measures_title_dict = {
    'latententropy': 'Latent Entropy',
    'mean': 'Mean',
    'std': 'Standard Deviation'
}

torch.manual_seed(42)
np.random.seed(42)

# Use centralized split config to ensure uniform train/val/test fractions across scripts.
from UNetImports.config import TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
train_cases, val_cases, test_cases = data.get_dataset_splits(
    SIMULATIONS_DIRECTORY, TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
)
# Select examples from the held-out test split.


def _parse_run_dir(name):
    tokens = name.split("_")
    if len(tokens) < 3:
        raise ValueError(f"Unrecognised run directory: {name}")

    timestamp = tokens[-1]
    tokens = tokens[:-1]

    try:
        comp_idx = next(i for i, tok in enumerate(tokens) if tok in {"Mx", "Mz"})
    except StopIteration as exc:
        raise ValueError(f"Missing component token in {name}") from exc

    measure = "_".join(tokens[:comp_idx])
    component = tokens[comp_idx]

    noise_type = None
    noise_level = None

    idx = comp_idx + 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in {"gaussian", "speckle"}:
            noise_type = tok
            if idx + 1 >= len(tokens):
                raise ValueError(f"Missing noise level in {name}")
            noise_level = float(tokens[idx + 1])
            idx += 1
        idx += 1

    return {
        "measure": measure,
        "component": component,
        "noise_type": noise_type,
        "noise_level": noise_level,
        "timestamp": timestamp,
    }


def _select_checkpoint(
    measure,
    component,
    noise_type,
    noise_level,
):
    if not os.path.isdir(MODELS_DIRECTORY):
        raise RuntimeError(f"Models directory not found: {MODELS_DIRECTORY}")

    candidates = []
    for entry in sorted(os.listdir(MODELS_DIRECTORY)):
        run_dir = os.path.join(MODELS_DIRECTORY, entry)
        best_path = os.path.join(run_dir, "best.pt")
        if not os.path.isdir(run_dir) or not os.path.isfile(best_path):
            continue
        try:
            meta = _parse_run_dir(entry)
        except ValueError:
            continue

        if meta["measure"] != measure or meta["component"] != component:
            continue
        if meta["noise_type"] != noise_type:
            continue
        if (meta["noise_level"] is None) != (noise_level is None):
            continue
        if noise_level is not None and abs(meta["noise_level"] - noise_level) > 1e-12:
            continue

        candidates.append((meta["timestamp"], best_path))

    if not candidates:
        raise RuntimeError(
            f"No checkpoints found for measure={measure}, component={component}, "
            f"noise_type={noise_type}, noise_level={noise_level}."
        )

    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]

def measure_filename(measure: str, component: str, noise_type, noise_variance: float) -> str:
    """
    Return the expected filename for a given measure/component and optional noise.
    """
    if noise_type is None:
        return {
            "latententropy":             f"LatentEntropy{component}.npy",
            "mean":                      f"Mean{component}.npy",
            "std":                       f"Std{component}.npy",
        }[measure]
    else:
        return {
            "latententropy":             f"LatentEntropy{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
            "mean":                      f"Mean{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
            "std":                       f"Std{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
        }[measure]

def load_single_sample(case_dir: str, filename_npy: str, measure: str, component: str):
    case_path = os.path.join(SIMULATIONS_DIRECTORY, case_dir)
    arr = np.load(os.path.join(case_path, filename_npy)).astype(np.float32)  # [H, W]

    # Use training-set normalization stats (saved during training). If stats file is missing,
    # compute from the noise-free training cases and persist it.
    try:
        mean, std = data.load_train_normalization_stats(SIMULATIONS_DIRECTORY, measure, component)
    except FileNotFoundError:
        mean, std = data.save_train_normalization_stats(
            SIMULATIONS_DIRECTORY, measure, component,
            TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
        )

    mean_f = float(mean)
    std_f = float(std) if std > 0 else 1.0
    arr_norm = (arr - mean_f) / std_f

    annot = df.Field.from_file(os.path.join(case_path, "regions000000.ovf")).array[:, :, 0, 0]
    annot = (annot > 0).astype(np.int64)

    image_batch = torch.from_numpy(arr_norm).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    annotation_batch = torch.from_numpy(annot).unsqueeze(0)             # [1,H,W]
    return image_batch, annotation_batch

# Use the same case for all mosaics and tiles
if len(test_cases) == 0:
    raise RuntimeError("No test cases found; check SIMULATIONS_DIRECTORY and splits.")
chosen_case = test_cases[25]

for NOISE_VARIANCE in noise_levels:
    images = {}

    for component in components:
        for measure in measures:
            for noise_type in noise_types:
                fname = measure_filename(measure, component, noise_type, NOISE_VARIANCE)
                image_batch, annotation_batch = load_single_sample(chosen_case, fname, measure, component)

                model_loaded = architecture.UNet(
                    in_channels=1,
                    out_channels=2,
                    use_dropout=USE_DROPOUT,
                    dropout_p=DROPOUT_P,
                ).to(DEVICE)
                model_path = _select_checkpoint(
                    measure=measure,
                    component=component,
                    noise_type=noise_type,
                    noise_level=None if noise_type is None else NOISE_VARIANCE,
                )
                print(f"[model] {model_path}")
                state = torch.load(model_path, map_location=DEVICE)
                model_state = state.get("model_state_dict", state)
                model_loaded.load_state_dict(model_state)
                model_loaded.eval()

                with torch.inference_mode():
                    logits = model_loaded(image_batch.to(DEVICE))    # [1,2,H,W]
                    predicted_classes_batch = logits.argmax(1)       # [1,H,W]

                fig, axs = plt.subplots(ncols=4, nrows=1, figsize=(10, 3))
                axs = np.expand_dims(axs, axis=0)

                axs[0, 0].set_title(measures_title_dict[measure], fontsize=12)
                axs[0, 1].set_title('Defect Regions', fontsize=12)
                axs[0, 2].set_title('Predicted Defect Regions', fontsize=12)
                axs[0, 3].set_title('Difference', fontsize=12)

                metric = DiceScore(num_classes=2, average='macro',
                                   include_background=False, input_format='index').to(DEVICE)
                pred_i = predicted_classes_batch[0].to(DEVICE)
                tgt_i  = annotation_batch[0].to(DEVICE).long()
                dice_value = metric(pred_i.unsqueeze(0), tgt_i.unsqueeze(0)).item()
                print(f"[var={NOISE_VARIANCE}] case={chosen_case} | {measure}-{component}-"
                      f"{'None' if noise_type is None else noise_type}: Dice={dice_value:.4f}")

                img_np  = image_batch[0, 0].cpu().numpy()
                tgt_np  = tgt_i.cpu().numpy()
                pred_np = pred_i.cpu().numpy()

                axs[0, 0].imshow(img_np.T, origin='lower', cmap='viridis')
                axs[0, 1].imshow(tgt_np.T, origin='lower', cmap='viridis')
                axs[0, 2].imshow(pred_np.T, origin='lower', cmap='viridis')

                difference = np.full((*img_np.shape, 3), 255, dtype=np.uint8)
                difference[(tgt_np == 0) & (pred_np != 0)] = np.array([0, 0, 255], dtype=np.uint8)
                difference[(tgt_np != 0) & (pred_np == 0)] = np.array([255, 0, 0], dtype=np.uint8)
                axs[0, 3].imshow(difference.transpose(1, 0, 2), origin='lower')

                title = (f"{measures_title_dict[measure]}, {component}, "
                         f"{'No Noise' if noise_type is None else f'{noise_type}, {NOISE_VARIANCE}'}")
                fig.suptitle(title, fontsize=20)
                plt.tight_layout()

                temp_noise = "None" if noise_type is None else f"{noise_type}-{NOISE_VARIANCE}"
                temp_path = os.path.join(OUT_DIR, f"temp_{measure}_{component}_{temp_noise}.png")
                plt.savefig(temp_path, dpi=200)
                plt.close(fig)

                with Image.open(temp_path) as im:
                    images[(measure, component, "None" if noise_type is None else noise_type)] = im.copy()
                os.remove(temp_path)

    rows = len(measures) * len(components)
    cols = len(noise_types)
    padding = 20

    sample_img = next(iter(images.values()))
    img_width, img_height = sample_img.size

    canvas_width = cols * img_width + (cols + 1) * padding
    canvas_height = rows * img_height + (rows + 1) * padding

    final_image = Image.new("RGB", (canvas_width, canvas_height), "white")

    for comp_idx, component in enumerate(components):
        for measure_idx, measure in enumerate(measures):
            global_row = comp_idx * len(measures) + measure_idx
            for col_idx, noise in enumerate(["None", "gaussian", "speckle"]):
                key = (measure, component, noise)
                x = padding + col_idx * (img_width + padding)
                y = padding + global_row * (img_height + padding)
                final_image.paste(images[key], (x, y))

    out_path = os.path.join(OUT_DIR, f'SupportingPredictionMosaic_noiseVar={NOISE_VARIANCE}.png')
    final_image.save(out_path)
    print(f"Saved mosaic: {out_path}")
