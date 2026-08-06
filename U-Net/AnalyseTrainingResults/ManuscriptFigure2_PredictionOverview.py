"""ManuscriptFigure2_PredictionOverview.py

Create manuscript Figure 2: overview of U-Net predictions.

Layout (requested):
  - 3 major columns: Mean, Standard Deviation, Latent Entropy
  - rows clustered by component (m_x, m_z), with noise as sub-rows
  - each (noise, component, measure) cell contains 3 panels (horizontal):
        measure | prediction | difference

The script mirrors the model-loading + checkpoint-selection logic from the
supporting prediction mosaic script, but uses a polished
matplotlib GridSpec layout with LaTeX-style mathtext labels.

Output:
  Figures/Figure2_PredictionOverview.(png|pdf)

Usage:
  python3 ManuscriptFigure2_PredictionOverview.py

Notes:
  - Uses noise variance = 1e-3 for Gaussian/Speckle rows (as specified).
  - Uses the first test case from the centralized dataset split.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, BoundaryNorm
import discretisedfield as df

# seaborn is required (assumed present for consistent palette handling).
import seaborn as sns


# -----------------------------------------------------------------------------
# Imports / path setup
# -----------------------------------------------------------------------------

THIS_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
UNET_DIR = os.path.join(PROJECT_ROOT, "U-Net")

if UNET_DIR not in sys.path:
    sys.path.insert(0, UNET_DIR)

from UNetImports import architecture, data  # noqa: E402
from UNetImports.config import TRAINING_SPLIT, VALIDATION_SPLIT, TEST_SPLIT, USE_DROPOUT, DROPOUT_P  # noqa: E402
from GenerateData.config import SIMULATIONS_DIRECTORY  # noqa: E402


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

NOISE_VARIANCE: float = 1e-3

MEASURES: List[str] = ["mean", "std", "latententropy"]
COMPONENTS: List[str] = ["Mx", "Mz"]
NOISE_TYPES: List[Optional[str]] = [None, "gaussian", "speckle"]

MEASURE_TITLES = {
    "mean": r"Mean $\mu$",
    "std": r"Standard Deviation $\sigma$",
    "latententropy": r"Latent Entropy LE",
}

NOISE_TITLES = {
    None: "No Noise",
    "gaussian": r"Gaussian Noise",
    "speckle": r"Speckle Noise",
}

MODELS_DIRECTORY = os.path.join(SIMULATIONS_DIRECTORY, "models")

OUT_DIR = os.path.join(PROJECT_ROOT, "Figures")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Match measure colors to the palette used in the manuscript Dice-score overview.
# We derive them from Seaborn's "colorblind" palette to guarantee consistency.
_palette = sns.color_palette("colorblind", n_colors=len(MEASURES)).as_hex()
MEASURE_COLOR = {m: c for m, c in zip(MEASURES, _palette)}


def _make_sequential_cmap(hex_color: str, name: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, ["#ffffff", hex_color])


MEASURE_CMAP = {
    m: _make_sequential_cmap(c, f"{m}_seq") for m, c in MEASURE_COLOR.items()
}

# Binary mask style: black background, white defect.
MASK_CMAP = ListedColormap(["#000000", "#ffffff"])

# Difference style:
#   -1 -> false negative (GT=1, Pred=0),
#    0 -> correct,
#   +1 -> false positive (GT=0, Pred=1).
DIFF_CMAP = ListedColormap(["#d73027", "#f0f0f0", "#4575b4"])
DIFF_NORM = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], DIFF_CMAP.N)


# -----------------------------------------------------------------------------
# Checkpoint selection (copied + lightly cleaned from AnalyseTrainingResults)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _RunMeta:
    measure: str
    component: str
    noise_type: Optional[str]
    noise_level: Optional[float]
    timestamp: str


def _parse_run_dir(name: str) -> _RunMeta:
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

    noise_type: Optional[str] = None
    noise_level: Optional[float] = None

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

    return _RunMeta(
        measure=measure,
        component=component,
        noise_type=noise_type,
        noise_level=noise_level,
        timestamp=timestamp,
    )


def _select_checkpoint(
    *,
    measure: str,
    component: str,
    noise_type: Optional[str],
    noise_level: Optional[float],
) -> str:
    if not os.path.isdir(MODELS_DIRECTORY):
        raise RuntimeError(f"Models directory not found: {MODELS_DIRECTORY}")

    candidates: List[Tuple[str, str]] = []
    for entry in sorted(os.listdir(MODELS_DIRECTORY)):
        run_dir = os.path.join(MODELS_DIRECTORY, entry)
        best_path = os.path.join(run_dir, "best.pt")
        if not os.path.isdir(run_dir) or not os.path.isfile(best_path):
            continue
        try:
            meta = _parse_run_dir(entry)
        except ValueError:
            continue

        if meta.measure != measure or meta.component != component:
            continue
        if meta.noise_type != noise_type:
            continue
        if (meta.noise_level is None) != (noise_level is None):
            continue
        if noise_level is not None and abs(meta.noise_level - noise_level) > 1e-12:
            continue

        candidates.append((meta.timestamp, best_path))

    if not candidates:
        raise RuntimeError(
            "No checkpoints found for "
            f"measure={measure}, component={component}, noise_type={noise_type}, noise_level={noise_level}."
        )

    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


# -----------------------------------------------------------------------------
# Data helpers
# -----------------------------------------------------------------------------


def _measure_filename(measure: str, component: str, noise_type: Optional[str], noise_variance: float) -> str:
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


def _load_ground_truth(case_dir: str) -> np.ndarray:
    case_path = os.path.join(SIMULATIONS_DIRECTORY, case_dir)
    annot = df.Field.from_file(os.path.join(case_path, "regions000000.ovf")).array[:, :, 0, 0]
    return (annot > 0).astype(np.int64, copy=False)


def _load_measure_arrays(
    *,
    case_dir: str,
    filename_npy: str,
    measure: str,
    component: str,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Return (raw_2d, model_input_batch[1,1,H,W])."""
    case_path = os.path.join(SIMULATIONS_DIRECTORY, case_dir)
    raw = np.load(os.path.join(case_path, filename_npy)).astype(np.float32, copy=False)  # [H, W]

    # Use training-set normalization stats (noise-free training cases).
    try:
        mean, std = data.load_train_normalization_stats(SIMULATIONS_DIRECTORY, measure, component)
    except FileNotFoundError:
        mean, std = data.save_train_normalization_stats(
            SIMULATIONS_DIRECTORY,
            measure,
            component,
            TRAINING_SPLIT,
            VALIDATION_SPLIT,
            TEST_SPLIT,
        )

    mean_f = float(mean)
    std_f = float(std) if std > 0 else 1.0
    norm = (raw - mean_f) / std_f
    batch = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    return raw, batch


def _predict_mask(*, image_batch: torch.Tensor, measure: str, component: str, noise_type: Optional[str]) -> np.ndarray:
    model = architecture.UNet(
        in_channels=1,
        out_channels=2,
        use_dropout=USE_DROPOUT,
        dropout_p=DROPOUT_P,
    ).to(DEVICE)

    ckpt = _select_checkpoint(
        measure=measure,
        component=component,
        noise_type=noise_type,
        noise_level=None if noise_type is None else NOISE_VARIANCE,
    )

    print(ckpt)

    state = torch.load(ckpt, map_location=DEVICE)
    model_state = state.get("model_state_dict", state)
    model.load_state_dict(model_state)
    model.eval()

    with torch.inference_mode():
        logits = model(image_batch.to(DEVICE))
        pred = logits.argmax(1)[0].detach().cpu().numpy().astype(np.int64)  # [H,W]
    return pred


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------


def _style_matplotlib() -> None:
    # Avoid hard dependency on LaTeX; use mathtext with a LaTeX-ish look.
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.titlesize": 12,
            "figure.titlesize": 14,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 120,
        }
    )


def _draw_mask(ax: plt.Axes, mask: np.ndarray) -> None:
    """Draw a binary mask (black background, white defect)."""
    ax.imshow(mask.T, origin="lower", cmap=MASK_CMAP, vmin=0, vmax=1, interpolation="nearest")


def _draw_difference(ax: plt.Axes, diff: np.ndarray) -> None:
    """Draw prediction-vs-ground-truth difference map with 3 discrete classes."""
    ax.imshow(diff.T, origin="lower", cmap=DIFF_CMAP, norm=DIFF_NORM, interpolation="nearest")


def main() -> None:
    _style_matplotlib()

    # Select a single case (first test case) to keep the figure comparable.
    _, _, test_cases = data.get_dataset_splits(
        SIMULATIONS_DIRECTORY,
        TRAINING_SPLIT,
        VALIDATION_SPLIT,
        TEST_SPLIT,
    )
    if not test_cases:
        raise RuntimeError("No test cases found; check SIMULATIONS_DIRECTORY and split fractions.")
    case = test_cases[25]

    print(f"[PredictionOverview] Using test case: {case}")

    gt = _load_ground_truth(case)

    # Figure geometry:
    #   per component: 3 data rows + 1 slim measure-colorbar row
    #   total rows = 2 * (3 + 1) = 8
    data_rows_per_comp = len(NOISE_TYPES)
    nrows = len(COMPONENTS) * (data_rows_per_comp + 1)
    ncols = len(MEASURES)

    height_ratios: List[float] = []
    for _ in COMPONENTS:
        height_ratios.extend([1.0] * data_rows_per_comp)
        height_ratios.append(0.055)

    # Each outer cell contains 3 subpanels, so we make the figure wide.
    fig = plt.figure(figsize=(15.5, 10.0), constrained_layout=False)
    outer = fig.add_gridspec(
        nrows=nrows,
        ncols=ncols,
        # Less sparse on the left; more breathing room at the top.
        left=0.075,
        right=0.99,
        bottom=0.05,
        top=0.905,
        wspace=0.08,
        hspace=0.18,
        height_ratios=height_ratios,
    )

    # Keep handles so we can place labels/headers precisely.
    top_row_axes: Dict[Tuple[int, int, int], plt.Axes] = {}
    first_col_axes: Dict[int, plt.Axes] = {}
    measure_panel_ref_axes: Dict[Tuple[int, int], plt.Axes] = {}
    cbar_axes_by_key: Dict[Tuple[int, int], plt.Axes] = {
        (comp_idx, col): fig.add_subplot(outer[comp_idx * (data_rows_per_comp + 1) + data_rows_per_comp, col])
        for comp_idx in range(len(COMPONENTS))
        for col in range(ncols)
    }

    # Precompute predictions + differences for all cells and gather global
    # per-(component, measure) limits for consistent colorbars without
    # over-compressing one component by the other's dynamic range.
    cell_data: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    measure_limits: Dict[Tuple[int, str], List[float]] = {
        (comp_idx, measure): [np.inf, -np.inf]
        for comp_idx in range(len(COMPONENTS))
        for measure in MEASURES
    }

    for comp_idx, component in enumerate(COMPONENTS):
        for noise_idx, noise_type in enumerate(NOISE_TYPES):
            row = comp_idx * (data_rows_per_comp + 1) + noise_idx
            for col, measure in enumerate(MEASURES):
                fname = _measure_filename(measure, component, noise_type, NOISE_VARIANCE)
                raw, image_batch = _load_measure_arrays(
                    case_dir=case,
                    filename_npy=fname,
                    measure=measure,
                    component=component,
                )
                pred = _predict_mask(
                    image_batch=image_batch,
                    measure=measure,
                    component=component,
                    noise_type=noise_type,
                )
                diff = pred.astype(np.int8) - gt.astype(np.int8)

                key = (row, col)
                cell_data[key] = {"raw": raw, "pred": pred, "diff": diff}

                key_limits = (comp_idx, measure)
                measure_limits[key_limits][0] = min(measure_limits[key_limits][0], float(np.min(raw)))
                measure_limits[key_limits][1] = max(measure_limits[key_limits][1], float(np.max(raw)))

    # Plot precomputed data.
    for comp_idx, component in enumerate(COMPONENTS):
        for noise_idx, noise_type in enumerate(NOISE_TYPES):
            row = comp_idx * (data_rows_per_comp + 1) + noise_idx

            for col, measure in enumerate(MEASURES):
                raw = cell_data[(row, col)]["raw"]
                pred = cell_data[(row, col)]["pred"]
                diff = cell_data[(row, col)]["diff"]

                inner = outer[row, col].subgridspec(1, 3, wspace=0.02)
                ax0 = fig.add_subplot(inner[0, 0])
                ax1 = fig.add_subplot(inner[0, 1])
                ax2 = fig.add_subplot(inner[0, 2])

                if row == 0:
                    top_row_axes[(row, col, 0)] = ax0
                    top_row_axes[(row, col, 2)] = ax2
                if col == 0:
                    first_col_axes[row] = ax0
                if noise_idx == 0:
                    measure_panel_ref_axes[(comp_idx, col)] = ax0

                # --- Panel 1: measure (raw values) ---
                vmin, vmax = measure_limits[(comp_idx, measure)]
                ax0.imshow(
                    raw.T,
                    origin="lower",
                    cmap=MEASURE_CMAP.get(measure),
                    vmin=vmin,
                    vmax=vmax,
                )
                # --- Panel 2: prediction ---
                _draw_mask(ax1, pred)
                # --- Panel 3: difference (pred - ground truth) ---
                _draw_difference(ax2, diff)

                for ax in (ax0, ax1, ax2):
                    ax.set_xticks([])
                    ax.set_yticks([])
                    # Subtle boundary box to make masks/panels read well.
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_linewidth(0.45)
                        spine.set_edgecolor("#d0d0d0")

                # Subpanel titles for each top major column.
                if row == 0:
                    ax0.set_title("Measure", pad=6)
                    ax1.set_title("Prediction", pad=6)
                    ax2.set_title("Difference", pad=6)

                # A subtle per-cell separator by turning on a faint background.
                for ax in (ax0, ax1, ax2):
                    ax.set_facecolor("#f7f7f7")

    # Measure colorbars (one per component-group and measure column), small
    # and in dedicated rows so alignment is preserved.
    for comp_idx in range(len(COMPONENTS)):
        for col, measure in enumerate(MEASURES):
            # Make each colorbar span only the leftmost inner panel width
            # (the measure panel), not the full major column width.
            ref = measure_panel_ref_axes[(comp_idx, col)].get_position()
            cax = cbar_axes_by_key[(comp_idx, col)]
            cpos = cax.get_position()
            cax.set_position([ref.x0, cpos.y0 + 0.12 * cpos.height, ref.width, 0.76 * cpos.height])

            vmin, vmax = measure_limits[(comp_idx, measure)]
            sm = mpl.cm.ScalarMappable(
                cmap=MEASURE_CMAP[measure],
                norm=mpl.colors.Normalize(vmin=vmin, vmax=vmax),
            )
            sm.set_array([])
            cbar = fig.colorbar(
                sm,
                cax=cax,
                orientation="horizontal",
            )
            cbar.ax.tick_params(labelsize=6)
            cbar.outline.set_visible(True)
            cbar.outline.set_linewidth(0.8)
            cbar.outline.set_edgecolor("#5a5a5a")
            for spine in cbar.ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_edgecolor("#5a5a5a")

    # --- Column headers (Mean / Std / Latent entropy) ---
    for col, measure in enumerate(MEASURES):
        left_ax = top_row_axes[(0, col, 0)]
        right_ax = top_row_axes[(0, col, 2)]
        x0 = left_ax.get_position().x0
        x1 = right_ax.get_position().x1
        x = 0.5 * (x0 + x1)
        fig.text(x, 0.965, MEASURE_TITLES[measure], ha="center", va="top", fontsize=18)

    # --- Row labels (component groups + noise sublabels) ---
    # Place labels using axis positions in the first column.
    for comp_idx, comp in enumerate(COMPONENTS):
        # group spans three rows
        row0 = comp_idx * (data_rows_per_comp + 1) + 0
        row1 = comp_idx * (data_rows_per_comp + 1) + (data_rows_per_comp - 1)
        ax_a = first_col_axes[row0]
        ax_b = first_col_axes[row1]
        y0 = ax_a.get_position().y0
        y1 = ax_b.get_position().y1
        y = 0.5 * (y0 + y1)

        comp_label = r"$m_x$" if comp == "Mx" else r"$m_z$"

        fig.text(
            0.02,
            y,
            comp_label,
            ha="left",
            va="center",
            rotation=90,
            fontsize=18,
        )

        # noise labels (one per subrow)
        for noise_idx, noise_type in enumerate(NOISE_TYPES):
            row = comp_idx * (data_rows_per_comp + 1) + noise_idx
            ax = first_col_axes[row]
            yy = 0.5 * (ax.get_position().y0 + ax.get_position().y1)
            fig.text(0.060, yy, NOISE_TITLES[noise_type], ha="left", va="center", fontsize=11, rotation=90)

    out_base = os.path.join(OUT_DIR, "Figure2_PredictionOverview")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)

    print(f"Saved: {out_base}.png")
    print(f"Saved: {out_base}.pdf")


if __name__ == "__main__":
    main()
