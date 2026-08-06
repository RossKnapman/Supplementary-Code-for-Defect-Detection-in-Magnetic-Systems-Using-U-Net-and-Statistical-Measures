import os
import numpy as np
from skimage.util import random_noise
import torch
import discretisedfield as df
from tqdm import tqdm

from Utils import discretise_magnetisation_from_array
from config import N_BINS, NOISE_LEVELS, SIMULATIONS_DIRECTORY
import LatentMeasuresFunctions as lmf


# ---------- Config ----------
DIRECTORY = SIMULATIONS_DIRECTORY
CACHE_SUFFIX = '.npy'
ARRAY_DTYPE = np.float32
CONTINGENCY_TABLE_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ----------------------------


# --------- OVF I/O + Cache (no mmap) ----------
def list_ovf_files(sim_dir):
    return sorted(
        os.path.join(sim_dir, f)
        for f in os.listdir(sim_dir)
        if f.endswith('.ovf') and f.startswith('m')
    )

def ovf_to_components(file_path):
    """Read once, return Mx and Mz (assumes Nz == 1)."""
    field = df.Field.from_file(file_path)            # (Nx, Ny, Nz, 3)
    arr = field.array[:, :, 0, :]                    # (Nx, Ny, 3)
    return arr[..., 0], arr[..., 2]                  # Mx, Mz

def build_or_load_cache(sim_dir):
    """
    Build cache (Mx_series.npy, Mz_series.npy) as (Nx, Ny, T) float32.
    Return arrays loaded into RAM.
    """
    files = list_ovf_files(sim_dir)
    if not files:
        raise FileNotFoundError(f"No OVF files in {sim_dir}")

    mx_cache = os.path.join(sim_dir, 'Mx_series' + CACHE_SUFFIX)
    mz_cache = os.path.join(sim_dir, 'Mz_series' + CACHE_SUFFIX)

    def _valid(cache_path, T_expected, other_shape=None):
        if not os.path.exists(cache_path):
            return False
        try:
            arr = np.load(cache_path)
            ok = (arr.ndim == 3 and arr.shape[-1] == T_expected)
            if other_shape is not None:
                ok = ok and (tuple(arr.shape) == tuple(other_shape))
            return ok
        except Exception:
            return False

    if _valid(mx_cache, len(files)) and _valid(mz_cache, len(files)):
        mx = np.load(mx_cache)
        mz = np.load(mz_cache)
        return mx, mz

    mx0, mz0 = ovf_to_components(files[0])
    Nx, Ny = mx0.shape
    T = len(files)

    mx = np.empty((Nx, Ny, T), dtype=ARRAY_DTYPE)
    mz = np.empty((Nx, Ny, T), dtype=ARRAY_DTYPE)

    mx[..., 0] = mx0
    mz[..., 0] = mz0
    for ti, fp in enumerate(files[1:], start=1):
        mx_t, mz_t = ovf_to_components(fp)
        mx[..., ti] = mx_t
        mz[..., ti] = mz_t

    np.save(mx_cache, mx)
    np.save(mz_cache, mz)

    mx = np.load(mx_cache)
    mz = np.load(mz_cache)
    return mx, mz
# ----------------------------------------------


# --------- Measures on preloaded series ----------
def calculate_measures_from_series(m_component_series, sim_idx, component,
                                   n_bins, noise_type, noise_variance):
    directory = f'{DIRECTORY}/{sim_idx}.out'
    m = m_component_series

    if noise_type is not None:
        m = random_noise(m, mode=noise_type, var=noise_variance)

    means = np.mean(m, axis=2)
    stds = np.std(m, axis=2)

    component_suffixes = {0: 'Mx', 1: 'My', 2: 'Mz'}
    base_suffix = (f"{component_suffixes[component]}"
                   f"{'_NoiseType=' + noise_type + '_Var=' + str(noise_variance) if noise_type else ''}")

    np.save(f'{directory}/Mean{base_suffix}.npy', means.astype(np.float32, copy=False))
    np.save(f'{directory}/Std{base_suffix}.npy',  stds.astype(np.float32, copy=False))

    m_digitised = discretise_magnetisation_from_array(m, n_bins)

    N = m_digitised.shape[2]
    X = m_digitised[:, :, :N-1].reshape(-1, N-1)
    Y = m_digitised[:, :, 1:N].reshape(-1, N-1)

    data_type = torch.uint8 if n_bins < 256 else torch.int32
    X_t = torch.tensor(X, dtype=data_type)
    Y_t = torch.tensor(Y, dtype=data_type)

    contingency_tables = lmf.calculate_contingency_table(
        Y_t, X_t, n_bins, device=CONTINGENCY_TABLE_DEVICE
    )
    transition_matrices = lmf.calculate_transition_matrices(contingency_tables)

    batch_size, n, _ = contingency_tables.shape
    log_likelihood_arrays = torch.zeros((batch_size, n), dtype=torch.float32)
    latent_entropy_arrays = torch.zeros((batch_size, n), dtype=torch.float32)
    EPSILON = torch.tensor(1e-16, dtype=torch.float32)

    for K in range(1, n + 1):
        trans = transition_matrices[:, K - 1]
        log_likelihood_arrays[:, K - 1] = torch.sum(
            contingency_tables * torch.log(torch.maximum(EPSILON, trans)), dim=(1, 2)
        )
        latent_entropy_arrays[:, K - 1] = -(1.0 / n) * torch.sum(
            trans * torch.log(torch.maximum(EPSILON, trans)), dim=(1, 2)
        )

    p_K_arrays = lmf.calculate_posterior_probabilities(log_likelihood_arrays, N)
    Nx, Ny = m_component_series.shape[:2]
    expected_latent_entropy = torch.sum(p_K_arrays * latent_entropy_arrays, dim=1)\
                                 .reshape(Nx, Ny).cpu().numpy()

    np.save(f'{directory}/LatentEntropy{base_suffix}.npy',
            expected_latent_entropy.astype(np.float32, copy=False))
# -------------------------------------------------


# ----------------- Main -----------------
if __name__ == "__main__":
    noise_types = [None, 'gaussian', 'speckle']

    simulation_indices = sorted([
        int(name.replace('.out', ''))
        for name in os.listdir(DIRECTORY)
        if name.endswith('.out') and name.replace('.out', '').isdigit()
    ])

    for noise_type in noise_types:
        variances = NOISE_LEVELS if noise_type is not None else [None]
        for noise_variance in variances:
            print(f'Processing noise type: {noise_type}, variance: {noise_variance}')
            for sim_idx in tqdm(simulation_indices, desc="Calculations", unit="calculation"):
                sim_dir = f'{DIRECTORY}/{sim_idx}.out'
                mx, mz = build_or_load_cache(sim_dir)

                calculate_measures_from_series(
                    mx, sim_idx, 0, N_BINS, noise_type, noise_variance
                )

                calculate_measures_from_series(
                    mz, sim_idx, 2, N_BINS, noise_type, noise_variance
                )
