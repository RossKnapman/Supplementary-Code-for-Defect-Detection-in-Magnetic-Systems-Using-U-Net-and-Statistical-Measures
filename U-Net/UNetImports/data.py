import os
from typing import List, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, SequentialSampler
import discretisedfield as df
from tqdm import tqdm


# ---------- Dataset ----------

class LatentMeasuresDataset(Dataset):
    """
    Returns:
        array: FloatTensor [1, H, W]
        annotation: LongTensor [H, W] with classes {0,1}
    """
    def __init__(
        self,
        latent_entropy_arrays: List[np.ndarray],
        annotation_arrays: List[np.ndarray],
        mean: float,
        std: float,
    ):
        assert len(latent_entropy_arrays) == len(annotation_arrays)
        self.arrays = latent_entropy_arrays
        self.annots = annotation_arrays
        self.mean = float(mean)
        self.std = float(std) if std > 0 else 1.0  # guard against zero std

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # X
        x = self.arrays[idx].astype(np.float32, copy=False)             # [H, W]
        x = (x - self.mean) / self.std
        x = torch.from_numpy(x).unsqueeze(0)                            # [1, H, W]

        # y (already remapped to {0,1} during loading)
        y = torch.from_numpy(self.annots[idx].astype(np.int64, copy=False))  # [H, W]

        return x, y


# ---------- Stats ----------

def compute_mean_std_from_arrays(arrays: List[np.ndarray]) -> Tuple[float, float]:
    """
    Streaming mean/std to avoid stacking in memory.
    """
    total = 0.0
    total_sq = 0.0
    count = 0

    for arr in arrays:
        a = arr.astype(np.float64, copy=False)
        total += a.sum()
        total_sq += (a * a).sum()
        count += a.size

    mean = total / count
    var = max(total_sq / count - mean * mean, 0.0)
    std = np.sqrt(var)
    return float(mean), float(std)


# ---------- Normalisation stats helpers ----------
def get_norm_stats_path(simulations_directory: str, measure: str, component: str) -> str:
    """
    Path where precomputed normalization stats (mean/std) are stored for a given
    simulations directory, measure and component.
    """
    return os.path.join(simulations_directory, f"normstats_{measure}_{component}.npz")


def save_train_normalization_stats(
    simulations_directory: str,
    measure: str,
    component: str,
    training_split: float,
    validation_split: float,
    test_split: float,
    directories: Optional[List[str]] = None,
) -> Tuple[float, float]:
    """
    Compute mean/std from the noise-free training cases and save to a .npz file.
    Returns (mean, std).
    """
    # Determine train case names
    train_cases, _, _ = get_dataset_splits(simulations_directory, training_split, validation_split, test_split, directories)

    # Determine directory ordering used by get_dataset_splits
    if directories is None:
        dirs = [d for d in sorted(os.listdir(simulations_directory)) if d.endswith(".out")]
    else:
        dirs = list(directories)

    index_map = {d: i for i, d in enumerate(dirs)}
    try:
        train_idx = [index_map[c] for c in train_cases]
    except KeyError as e:
        raise RuntimeError(f"Case returned by get_dataset_splits not found in discovered directories: {e}")

    # Noise-free filenames
    clean_measures_array_dict = {
        "latententropy":             f"LatentEntropy{component}.npy",
        "mean":                      f"Mean{component}.npy",
        "std":                       f"Std{component}.npy",
    }

    train_clean_arrays: List[np.ndarray] = []
    for idx in train_idx:
        case_dir = os.path.join(simulations_directory, dirs[idx])
        clean_array_path = os.path.join(case_dir, clean_measures_array_dict[measure])
        if not os.path.exists(clean_array_path):
            raise FileNotFoundError(f"Noise-free file required for normalization not found: {clean_array_path}")
        arr_clean = np.load(clean_array_path)
        if arr_clean.ndim != 2:
            raise ValueError(f"Expected 2D array at {clean_array_path}, got shape {arr_clean.shape}")
        train_clean_arrays.append(arr_clean)

    mean, std = compute_mean_std_from_arrays(train_clean_arrays)

    # Persist stats so downstream analysis scripts can reuse them
    stats_path = get_norm_stats_path(simulations_directory, measure, component)
    try:
        np.savez(stats_path, mean=mean, std=std)
    except Exception:
        # Saving is best-effort; do not fail the pipeline if persistence fails.
        pass

    return mean, std


def load_train_normalization_stats(simulations_directory: str, measure: str, component: str) -> Tuple[float, float]:
    """
    Load previously saved normalization stats. Raises FileNotFoundError if the stats
    file does not exist.
    """
    stats_path = get_norm_stats_path(simulations_directory, measure, component)
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Normalization stats file not found: {stats_path}. "
                                f"Run training or call save_train_normalization_stats(...) to generate it.")
    with np.load(stats_path) as d:
        return float(d["mean"].item()), float(d["std"].item())


# ---------- Loader ----------

def get_dataloaders(
    measure: str,
    component: str,
    simulations_directory: str,
    training_split: float,
    validation_split: float,
    test_split: float,
    noise_type: str,
    noise_variance: float,
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Builds train/val/test DataLoaders for binary segmentation.

    Behaviour:
      - Splits are created deterministically from the sorted directory order (stable across runs).
      - Every call returns
        deterministic, disjoint train/validation/test datasets.
    regions000000.ovf labels e.g. {0,1,2,3,4} are collapsed to {0,1} by mapping >0 -> 1.
    """

    # Filenames
    if noise_type is not None:
        measures_array_dict = {
            "latententropy":             f"LatentEntropy{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
            "mean":                      f"Mean{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
            "std":                       f"Std{component}_NoiseType={noise_type}_Var={noise_variance}.npy",
        }
    else:
        measures_array_dict = {
            "latententropy":             f"LatentEntropy{component}.npy",
            "mean":                      f"Mean{component}.npy",
            "std":                       f"Std{component}.npy",
        }

    # Discover cases
    directories = [d for d in sorted(os.listdir(simulations_directory)) if d.endswith(".out")]
    if not directories:
        raise FileNotFoundError(f"No '*.out' folders found in {simulations_directory}")

    # Load arrays + annotations into RAM (fast I/O, safe memory use)
    array_data: List[np.ndarray] = []
    annotation_data: List[np.ndarray] = []

    for directory in tqdm(directories, desc="Loading into RAM"):
        case_dir = os.path.join(simulations_directory, directory)
        array_path = os.path.join(case_dir, measures_array_dict[measure])
        annot_path = os.path.join(case_dir, "regions000000.ovf")

        # X
        arr = np.load(array_path)  # shape [H, W]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array at {array_path}, got shape {arr.shape}")

        # y: collapse 1..4 -> 1 (i.e. any region labelled with a number other than 0 mapped to 1 to produce binary defect/non-defect mask)
        annot = df.Field.from_file(annot_path).array[:, :, 0, 0]
        annot = (annot > 0).astype(np.int64, copy=False)  # {0,1}

        array_data.append(arr)
        annotation_data.append(annot)

    # Reproducible split
    N = len(array_data)
    if N < 3:
        raise ValueError(f"Need at least 3 samples, got {N}")

    if not np.isclose(training_split + validation_split + test_split, 1.0):
        raise ValueError("Splits must sum to 1.0")

    # Use centralized splitting utility to avoid duplicated logic.
    # get_dataset_splits returns lists of directory names; map these back to indices.
    train_cases, val_cases, test_cases = get_dataset_splits(
        simulations_directory, training_split, validation_split, test_split, directories
    )
    index_map = {d: i for i, d in enumerate(directories)}
    try:
        train_idx = [index_map[c] for c in train_cases]
        val_idx = [index_map[c] for c in val_cases]
        test_idx = [index_map[c] for c in test_cases]
    except KeyError as e:
        raise RuntimeError(f"Case returned by get_dataset_splits not found in discovered directories: {e}")

    # Load normalization stats: prefer precomputed training stats to avoid repeating work.
    # If the stats file is missing, compute from noise-free training cases and persist via helper.
    try:
        mean, std = load_train_normalization_stats(simulations_directory, measure, component)
    except FileNotFoundError:
        # compute and save training stats (uses noise-free training cases)
        mean, std = save_train_normalization_stats(
            simulations_directory, measure, component,
            training_split, validation_split, test_split,
            directories
        )

    # Build datasets
    train_ds = LatentMeasuresDataset(
        [array_data[i] for i in train_idx],
        [annotation_data[i] for i in train_idx],
        mean, std,
    )
    val_ds = LatentMeasuresDataset(
        [array_data[i] for i in val_idx],
        [annotation_data[i] for i in val_idx],
        mean, std,
    )
    test_ds = LatentMeasuresDataset(
        [array_data[i] for i in test_idx],
        [annotation_data[i] for i in test_idx],
        mean, std,
    )

    # DataLoader params
    # Reduce worker usage to prevent file-descriptor exhaustion across many sequential runs.
    num_workers = 0
    pin_memory = torch.cuda.is_available()
    persistent = False

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent, drop_last=False,
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        sampler=SequentialSampler(val_ds), num_workers=num_workers,
        pin_memory=pin_memory, persistent_workers=persistent, drop_last=False,
    )
    test_dl = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        sampler=SequentialSampler(test_ds), num_workers=num_workers,
        pin_memory=pin_memory, persistent_workers=persistent, drop_last=False,
    )

    return train_dl, val_dl, test_dl


# ---------- Utility: case splits ----------
def get_dataset_splits(
    simulations_directory: str,
    training_split: float,
    validation_split: float,
    test_split: float,
    directories: Optional[List[str]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Deterministically split the sorted list of case directories into train/val/test.

    Parameters:
      - simulations_directory: path used when `directories` is not provided.
      - directories: optional precomputed list of directory names (sorted) to split.

    Returns:
      A tuple of three lists (train_cases, val_cases, test_cases). Behaviour is deterministic:
      when `directories` is None they are taken from sorted(os.listdir(simulations_directory));
      otherwise the provided list is used.
    """
    if directories is None:
        directories = [d for d in sorted(os.listdir(simulations_directory)) if d.endswith(".out")]
    N = len(directories)
    if N < 3:
        raise ValueError(f"Need at least 3 samples, got {N}")
    if not np.isclose(training_split + validation_split + test_split, 1.0):
        raise ValueError("Splits must sum to 1.0")

    indices = np.arange(N)
    n_train = int(round(training_split * N))
    n_val = int(round(validation_split * N))
    # remainder goes to test
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_cases = [directories[i] for i in train_idx]
    val_cases = [directories[i] for i in val_idx]
    test_cases = [directories[i] for i in test_idx]

    return train_cases, val_cases, test_cases
