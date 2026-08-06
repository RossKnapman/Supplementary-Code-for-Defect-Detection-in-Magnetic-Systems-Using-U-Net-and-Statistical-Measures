import os
import sys
import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from torchmetrics.segmentation import DiceScore
import discretisedfield as df


# Ensure both U-Net imports and top-level project packages are available when
# running this script from U-Net/AnalyseTrainingResults.
THIS_DIR = os.path.dirname(__file__)
UNET_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
for path in (UNET_DIR, PROJECT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from UNetImports import architecture, data  # noqa: E402
from UNetImports.config import (  # noqa: E402
    TRAINING_SPLIT,
    VALIDATION_SPLIT,
    TEST_SPLIT,
    USE_DROPOUT,
    DROPOUT_P,
)
from GenerateData.config import NOISE_LEVELS, SIMULATIONS_DIRECTORY  # noqa: E402


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIM_DIR = SIMULATIONS_DIRECTORY
MODELS_DIRECTORY = os.path.join(SIM_DIR, "models")

OUT_DIR = os.path.join(PROJECT_ROOT, "Figures")
OUTPUT_BASE = os.path.join(OUT_DIR, "Figure3_DiceScoreOverview")

MEASURES = ["mean", "std", "latententropy"]
COMPONENTS = ["Mx", "Mz"]
NOISE_TYPES = ["gaussian", "speckle"]
NOISE_LEVELS = list(NOISE_LEVELS)
BATCH_SIZE = 32
DATASET_LIMIT = None  # None -> all test cases

PLOT_COLUMNS = ["clean"] + NOISE_TYPES

COLUMN_TITLES = {
    "clean": "Clean",
    "gaussian": "Gaussian Noise",
    "speckle": "Speckle Noise",
}

COMPONENT_LABELS = {
    "Mx": r"$m_x$",
    "Mz": r"$m_z$",
}

MEASURE_LABELS = {
    "mean": r"$\mu$",
    "std": r"$\sigma$",
    "latententropy": r"LE",
}


def _build_palette():
    """Return a colorblind-friendly palette keyed by measure.

    Uses Seaborn's "colorblind" palette.
    """

    colors = sns.color_palette("colorblind", n_colors=len(MEASURES)).as_hex()
    return {measure: color for measure, color in zip(MEASURES, colors)}


PALETTE = _build_palette()


def _configure_matplotlib(use_tex: bool) -> None:
    # Start from Matplotlib defaults so external Seaborn/ggplot style state
    # cannot leak in as grey axes with white grid lines.
    plt.style.use("default")

    if use_tex:
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "axes.unicode_minus": False,
        })
    else:
        plt.rcParams.update({
            "text.usetex": False,
            "font.family": "DejaVu Serif",
        })

    # Force the older comparison plot appearance: white subplot backgrounds
    # and grey grid lines. The per-axis grid call below still controls the
    # dotted linestyle, linewidth, and alpha.
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": "0.75",
    })


def _measure_filename(measure: str, component: str, noise_type, noise_variance: float) -> str:
    if noise_type is None:
        return {
            "latententropy": f"LatentEntropy{component}.npy",
            "mean": f"Mean{component}.npy",
            "std": f"Std{component}.npy",
        }[measure]
    return {
        "latententropy": f"LatentEntropy{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
        "mean": f"Mean{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
        "std": f"Std{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
    }[measure]


def _parse_run_dir(name: str):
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


def _select_checkpoint(measure: str, component: str, noise_type, noise_level) -> str:
    if not os.path.isdir(MODELS_DIRECTORY):
        raise RuntimeError(f"Models directory not found: {MODELS_DIRECTORY}")

    selected_path = None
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
        if selected_path is not None:
            raise RuntimeError(
                f"Multiple checkpoints found for measure={measure}, component={component}, "
                f"noise_type={noise_type}, noise_level={noise_level}."
            )
        selected_path = best_path

    if selected_path is None:
        raise RuntimeError(
            f"No checkpoints found for measure={measure}, component={component}, "
            f"noise_type={noise_type}, noise_level={noise_level}."
        )
    return selected_path


def _load_dataset(measure: str, component: str, noise_type, noise_var, cases) -> DataLoader:
    filename = _measure_filename(measure, component, noise_type, noise_var)
    selected_cases = list(cases)
    if DATASET_LIMIT is not None:
        selected_cases = selected_cases[:DATASET_LIMIT]

    arrays, labels = [], []
    desc = f"Loading {measure}-{component} ({noise_type or 'clean'}, {noise_var})"
    for case in tqdm(selected_cases, desc=desc, leave=False):
        case_dir = os.path.join(SIM_DIR, case)
        arr = np.load(os.path.join(case_dir, filename)).astype(np.float32)[None, ...]
        arrays.append(torch.from_numpy(arr))

        annot = df.Field.from_file(os.path.join(case_dir, "regions000000.ovf")).array[:, :, 0, 0]
        labels.append(torch.from_numpy((annot > 0).astype(np.uint8)).long())

    X = torch.stack(arrays)
    y = torch.stack(labels)

    try:
        mean, std = data.load_train_normalization_stats(SIM_DIR, measure, component)
    except FileNotFoundError:
        mean, std = data.save_train_normalization_stats(
            SIM_DIR,
            measure,
            component,
            TRAINING_SPLIT,
            VALIDATION_SPLIT,
            TEST_SPLIT,
        )

    std = float(std) if std > 0 else 1e-8
    X = (X - float(mean)) / std

    return DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )


def _build_model():
    return architecture.UNet(
        in_channels=1,
        out_channels=2,
        use_dropout=USE_DROPOUT,
        dropout_p=DROPOUT_P,
    ).to(DEVICE)


def _load_model(measure: str, component: str, noise_type, noise_level):
    checkpoint_path = _select_checkpoint(measure, component, noise_type, noise_level)
    model = _build_model()
    state = torch.load(checkpoint_path, map_location=DEVICE)
    model_state = state.get("model_state_dict", state)
    model.load_state_dict(model_state)
    model.eval()
    return model


def _eval_model(model, loader: DataLoader, description: str):
    metric = DiceScore(
        num_classes=2,
        average="macro",
        include_background=False,
        input_format="index",
    ).to(DEVICE)
    scores = []
    model.eval()
    with torch.inference_mode():
        for X, y in tqdm(loader, desc=description, leave=False):
            preds = model(X.to(DEVICE)).argmax(1)
            scores.append(metric(preds, y.to(DEVICE).long()).item())
    return scores


def _evaluation_jobs():
    for component in COMPONENTS:
        for measure in MEASURES:
            yield ("baseline", component, measure, None, None)

    for component in COMPONENTS:
        for measure in MEASURES:
            for noise_type in NOISE_TYPES:
                for noise_level in NOISE_LEVELS:
                    yield ("clean", component, measure, noise_type, noise_level)

    for component in COMPONENTS:
        for measure in MEASURES:
            for noise_type in NOISE_TYPES:
                for noise_level in NOISE_LEVELS:
                    yield ("noise", component, measure, noise_type, noise_level)


def _compute_results(cases):
    results = {}
    clean_models = {}

    jobs = list(_evaluation_jobs())
    for job_type, component, measure, noise_type, noise_level in tqdm(
        jobs,
        desc="Overall Dice evaluations",
        unit="job",
    ):
        if job_type == "baseline":
            tqdm.write(f"Baseline: {component} {measure} on clean data")
            model = clean_models.get((component, measure))
            if model is None:
                model = _load_model(measure, component, None, None)
                clean_models[(component, measure)] = model
            loader = _load_dataset(measure, component, None, 0.0, cases)
            key = (component, "baseline", 0.0, measure, "clean")
            results[key] = _eval_model(model, loader, "Evaluating baseline")

        elif job_type == "clean":
            tqdm.write(f"Clean-trained: {component} {measure} on {noise_type} noise={noise_level}")
            model = clean_models.get((component, measure))
            if model is None:
                model = _load_model(measure, component, None, None)
                clean_models[(component, measure)] = model
            loader = _load_dataset(measure, component, noise_type, noise_level, cases)
            key = (component, noise_type, noise_level, measure, "clean")
            results[key] = _eval_model(model, loader, "Evaluating clean-trained")

        elif job_type == "noise":
            tqdm.write(f"Noise-trained: {component} {measure} on {noise_type} noise={noise_level}")
            model = _load_model(measure, component, noise_type, noise_level)
            loader = _load_dataset(measure, component, noise_type, noise_level, cases)
            key = (component, noise_type, noise_level, measure, "noise")
            results[key] = _eval_model(model, loader, "Evaluating noise-trained")

        else:
            raise ValueError(f"Unknown evaluation job type: {job_type}")

    return results


def _mean_std(values):
    if not values:
        return np.nan, np.nan
    return float(np.mean(values)), float(np.std(values))


def _format_noise(val):
    if val == 0:
        return "Clean"
    text = f"{val:.0e}"
    _, exp = text.split("e")
    return f"$10^{{{int(exp)}}}$"


def _bar_with_error(ax, x_pos, height, err, *, color, hatch, width):
    if np.isnan(height):
        return
    ax.bar(
        x_pos,
        height,
        width=width,
        color=color,
        edgecolor="black",
        linewidth=0.6,
        hatch=hatch,
        yerr=err if err > 0 else None,
        capsize=3,
        zorder=3,
    )


def _plot_figure(results):
    x_spacing = 1.15
    noise_count = len(NOISE_LEVELS)
    noise_x_positions = np.arange(noise_count) * x_spacing
    clean_xlim = (-0.5 * x_spacing, 0.5 * x_spacing)
    noisy_xlim = (-0.5 * x_spacing, (noise_count - 1) * x_spacing + 0.5 * x_spacing)

    fig, axs = plt.subplots(
        nrows=len(COMPONENTS),
        ncols=len(PLOT_COLUMNS),
        figsize=(16.0, 7.2),
        sharey=True,
        gridspec_kw={"width_ratios": [1.0, float(noise_count), float(noise_count)]},
    )

    for row_idx, component in enumerate(COMPONENTS):
        for col_idx, column_key in enumerate(PLOT_COLUMNS):
            ax = axs[row_idx, col_idx]
            if row_idx == 0:
                ax.set_title(COLUMN_TITLES.get(column_key, column_key), fontsize=12, pad=8)

            ax.set_ylim(0, 1.05)
            ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.6)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=10)
            if row_idx == 0:
                ax.tick_params(labelbottom=False)
                ax.set_xticklabels([])
            if col_idx == 0:
                component_label = COMPONENT_LABELS.get(component, component)
                ax.set_ylabel(f"{component_label} Dice Score", fontsize=12)

            if column_key == "clean":
                x_positions = np.arange(1) * x_spacing
                ax.set_xticks(x_positions)
                ax.set_xticklabels([_format_noise(0.0)])
                ax.tick_params(axis="x", pad=20)
                ax.set_xlim(clean_xlim)

                bar_width = 0.16
                offsets = (np.arange(len(MEASURES)) - (len(MEASURES) - 1) / 2.0) * bar_width

                for measure_idx, measure in enumerate(MEASURES):
                    ax.text(
                        x_positions[0] + offsets[measure_idx],
                        -0.04,
                        MEASURE_LABELS[measure],
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="top",
                        fontsize=10,
                    )
                    key = (component, "baseline", 0.0, measure, "clean")
                    mean, std = _mean_std(results.get(key, []))
                    _bar_with_error(
                        ax,
                        x_positions[0] + offsets[measure_idx],
                        mean,
                        std,
                        color=PALETTE[measure],
                        hatch="",
                        width=bar_width,
                    )
            else:
                noise_type = column_key
                x_positions = noise_x_positions
                ax.set_xticks(x_positions)
                ax.set_xticklabels([_format_noise(n) for n in NOISE_LEVELS])
                ax.tick_params(axis="x", pad=22)
                ax.set_xlim(noisy_xlim)

                if row_idx == len(COMPONENTS) - 1:
                    ax.set_xlabel("Noise Variance", fontsize=11)

                n_groups = len(MEASURES) * 2
                bar_width = 0.16
                offsets = (np.arange(n_groups) - (n_groups - 1) / 2.0) * bar_width
                group_centers = {
                    measure: float((offsets[measure_idx * 2] + offsets[measure_idx * 2 + 1]) / 2.0)
                    for measure_idx, measure in enumerate(MEASURES)
                }

                for x_base in x_positions:
                    for measure in MEASURES:
                        ax.text(
                            x_base + group_centers[measure],
                            -0.04,
                            MEASURE_LABELS[measure],
                            transform=ax.get_xaxis_transform(),
                            ha="center",
                            va="top",
                            fontsize=10,
                        )

                for measure_idx, measure in enumerate(MEASURES):
                    clean_offset = offsets[measure_idx * 2]
                    noise_offset = offsets[measure_idx * 2 + 1]

                    for x_idx, noise_level in enumerate(NOISE_LEVELS):
                        clean_key = (component, noise_type, noise_level, measure, "clean")
                        clean_mean, clean_std = _mean_std(results.get(clean_key, []))
                        _bar_with_error(
                            ax,
                            x_positions[x_idx] + clean_offset,
                            clean_mean,
                            clean_std,
                            color=PALETTE[measure],
                            hatch="",
                            width=bar_width,
                        )

                        noise_key = (component, noise_type, noise_level, measure, "noise")
                        noise_mean, noise_std = _mean_std(results.get(noise_key, []))
                        _bar_with_error(
                            ax,
                            x_positions[x_idx] + noise_offset,
                            noise_mean,
                            noise_std,
                            color=PALETTE[measure],
                            hatch="///",
                            width=bar_width,
                        )

    training_handles = [
        Patch(facecolor="white", edgecolor="black", label="Clean Data"),
        Patch(facecolor="white", edgecolor="black", hatch="///", label="Noisy Data"),
    ]
    fig.legend(
        handles=training_handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.035),
        ncol=2,
        frameon=True,
        fontsize=11,
        title="Trained On:",
        title_fontsize=11,
    )

    plt.tight_layout(rect=[0.03, 0.12, 1, 0.94])
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.savefig(OUTPUT_BASE + ".pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.savefig(OUTPUT_BASE + ".png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _parse_args():
    parser = argparse.ArgumentParser(description="Compute Dice scores and generate the combined Dice overview plot.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tex", action="store_true", help="Enable LaTeX rendering (default).")
    group.add_argument("--no-tex", action="store_true", help="Disable LaTeX rendering.")
    return parser.parse_args()


def main():
    args = _parse_args()
    use_tex = not args.no_tex
    if args.tex:
        use_tex = True
    _configure_matplotlib(use_tex)

    _, _, test_cases = data.get_dataset_splits(
        SIM_DIR,
        TRAINING_SPLIT,
        VALIDATION_SPLIT,
        TEST_SPLIT,
    )
    print(f"Using {len(test_cases)} test cases on device: {DEVICE}")

    results = _compute_results(test_cases)
    _plot_figure(results)
    print(f"Saved: {OUTPUT_BASE}.pdf")
    print(f"Saved: {OUTPUT_BASE}.png")


if __name__ == "__main__":
    main()
