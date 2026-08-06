import os
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing import event_accumulator
import sys

# Ensure U-Net package is importable when running from AnalyseTrainingResults.
# Importing UNetImports triggers adding the project root to sys.path so that
# top-level packages like GenerateData become importable.
THIS_DIR = os.path.dirname(__file__)
UNET_DIR = os.path.abspath(os.path.join(THIS_DIR, '..'))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, '..', '..'))
sys.path.insert(0, UNET_DIR)
from UNetImports import __init__ as _unet_init  # side-effect: add project root
from GenerateData.config import NOISE_LEVELS

noise_types = [None, 'gaussian', 'speckle']
noise_levels = NOISE_LEVELS
measures = ['mean', 'std', 'latententropy']
components = ['Mx', 'Mz']

RUNS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "runs"))
OUT_DIR = os.path.join(PROJECT_ROOT, 'Figures', 'SupportingTrainingCurves')
os.makedirs(OUT_DIR, exist_ok=True)

rows = len(measures) * len(components)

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


def _select_run_dir(
    measure,
    component,
    noise_type,
    noise_level,
):
    if not os.path.isdir(RUNS_DIR):
        raise FileNotFoundError(f"Runs directory not found: {RUNS_DIR}")

    candidates = []
    for entry in os.listdir(RUNS_DIR):
        run_dir = os.path.join(RUNS_DIR, entry)
        if not os.path.isdir(run_dir):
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
        candidates.append((meta["timestamp"], entry))

    if not candidates:
        raise FileNotFoundError(
            f"No run directory found for measure={measure}, component={component}, "
            f"noise_type={noise_type}, noise_level={noise_level}."
        )

    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]

for noise_level in noise_levels:
    colors = sns.color_palette('deep', len(noise_types))

    # train | val | right-hand label column
    fig, axs = plt.subplots(
        rows, 3, sharex=True, figsize=(12, 20),
        constrained_layout=True,
        gridspec_kw={'width_ratios': [1, 1, 0.08]}
    )

    for comp_idx, component in enumerate(components):
        for measure_idx, measure in enumerate(measures):
            row_idx = comp_idx * len(measures) + measure_idx

            missing_labels = []
            for noise_idx, noise in enumerate(noise_types):
                if noise is None:
                    noise_label = 'none'
                    try:
                        run_name = _select_run_dir(measure, component, None, None)
                    except FileNotFoundError:
                        axs[row_idx, 0].plot([], [], label=f"{noise_label} (missing)",
                                             color=colors[noise_idx], linestyle='--')
                        axs[row_idx, 1].plot([], [], label=f"{noise_label} (missing)",
                                             color=colors[noise_idx], linestyle='--')
                        missing_labels.append(noise_label)
                        continue
                else:
                    noise_label = f'{noise} {noise_level}'
                    try:
                        run_name = _select_run_dir(measure, component, noise, noise_level)
                    except FileNotFoundError:
                        axs[row_idx, 0].plot([], [], label=f"{noise_label} (missing)",
                                             color=colors[noise_idx], linestyle='--')
                        axs[row_idx, 1].plot([], [], label=f"{noise_label} (missing)",
                                             color=colors[noise_idx], linestyle='--')
                        missing_labels.append(noise_label)
                        continue

                directory = os.path.join(RUNS_DIR, run_name)
                event_files = [f for f in os.listdir(directory) if f.startswith('events.out.tfevents')]
                if not event_files:
                    axs[row_idx, 0].plot([], [], label=f"{noise_label} (missing)",
                                         color=colors[noise_idx], linestyle='--')
                    axs[row_idx, 1].plot([], [], label=f"{noise_label} (missing)",
                                         color=colors[noise_idx], linestyle='--')
                    missing_labels.append(noise_label)
                    continue

                event_files.sort()
                ea = event_accumulator.EventAccumulator(os.path.join(directory, event_files[0]))
                ea.Reload()

                tags = ea.Tags().get('scalars', [])
                if 'Dice/Train' not in tags or 'Dice/Validation' not in tags:
                    axs[row_idx, 0].plot([], [], label=f"{noise_label} (missing)",
                                         color=colors[noise_idx], linestyle='--')
                    axs[row_idx, 1].plot([], [], label=f"{noise_label} (missing)",
                                         color=colors[noise_idx], linestyle='--')
                    missing_labels.append(noise_label)
                    continue

                training_dice_list = [e.value for e in ea.Scalars('Dice/Train')]
                validation_dice_list = [e.value for e in ea.Scalars('Dice/Validation')]

                axs[row_idx, 0].plot(training_dice_list, label=noise_label, color=colors[noise_idx])
                axs[row_idx, 1].plot(validation_dice_list, label=noise_label, color=colors[noise_idx])

            # Styling
            for col in [0, 1]:
                axs[row_idx, col].grid(True, linestyle='--', alpha=0.6)
                axs[row_idx, col].axhline(1.0, color='gray', linestyle=':', linewidth=1)
            axs[row_idx, 0].set_ylabel('Dice Score')

            # Right-hand label in its own axis to avoid overlap
            label_ax = axs[row_idx, 2]
            label_ax.axis('off')
            label_ax.text(0.5, 0.5, f'{measure}, {component}',
                          rotation=270, va='center', ha='center', fontsize=16)
            if missing_labels:
                missing_text = ", ".join(missing_labels)
                for col in [0, 1]:
                    axs[row_idx, col].text(
                        0.02, 0.02, f"Missing: {missing_text}",
                        transform=axs[row_idx, col].transAxes,
                        fontsize=8, color='gray', ha='left', va='bottom'
                    )

    axs[0, 0].set_title('Training')
    axs[0, 1].set_title('Validation')

    for ax in axs[-1, :2]:
        ax.set_xlabel('Epochs')

    axs[0, 1].legend(title='Noise Type')

    # Save per noise level
    plt.savefig(os.path.join(OUT_DIR, f'SupportingTrainingCurves_noiseVar={noise_level}.png'), dpi=300)
    plt.close(fig)
