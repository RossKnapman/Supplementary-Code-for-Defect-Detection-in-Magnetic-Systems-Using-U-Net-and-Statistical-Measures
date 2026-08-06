import os
import random
from typing import List, Tuple
import numpy as np
import re
import discretisedfield as df

# Small helper I/O functions shared by multiple scripts ---------------------------------------
def list_ovf_files(sim_dir):
    """Return sorted list of full paths for OVF files beginning with 'm' in sim_dir."""
    return sorted(os.path.join(sim_dir, f) for f in os.listdir(sim_dir)
                  if f.endswith('.ovf') and f.startswith('m'))

def ovf_to_components(file_path):
    """Read an OVF file and return (Mx, Mz) arrays for that frame."""
    field = df.Field.from_file(file_path)
    arr = field.array[:, :, 0, :]
    return arr[..., 0], arr[..., 2]

def build_or_load_cache(sim_dir, cache_suffix='.npy', array_dtype=np.float32):
    """
    Load cached Mx_series.npy / Mz_series.npy from sim_dir if present and valid.
    Otherwise read OVF files in sim_dir, build arrays of shape (Nx, Ny, T) and save caches.

    Returns (mx, mz) as numpy arrays with dtype=array_dtype.
    """
    mx_cache = os.path.join(sim_dir, 'Mx_series' + cache_suffix)
    mz_cache = os.path.join(sim_dir, 'Mz_series' + cache_suffix)

    # Quick validity check
    if os.path.exists(mx_cache) and os.path.exists(mz_cache):
        try:
            mx = np.load(mx_cache)
            mz = np.load(mz_cache)
            return mx, mz
        except Exception:
            # If cache is corrupt, fall through and rebuild
            pass

    files = list_ovf_files(sim_dir)
    if not files:
        raise FileNotFoundError(f"No OVF files in {sim_dir}")

    mx0, mz0 = ovf_to_components(files[0])
    Nx, Ny = mx0.shape
    T = len(files)

    mx = np.empty((Nx, Ny, T), dtype=array_dtype)
    mz = np.empty((Nx, Ny, T), dtype=array_dtype)
    mx[..., 0], mz[..., 0] = mx0, mz0

    for ti, fp in enumerate(files[1:], start=1):
        mx_t, mz_t = ovf_to_components(fp)
        mx[..., ti] = mx_t
        mz[..., ti] = mz_t

    # Save caches for faster subsequent loads
    np.save(mx_cache, mx)
    np.save(mz_cache, mz)

    return mx, mz
# --------------------------------------------------------------------------------------------


def generate_irregular_defects_by_region(
    grid_size: int,
    num_defects: int,
    characteristic_size: float
) -> List[Tuple[int, int, int]]:
    """
    Generate irregular, simply connected defects for multiple regions on a 2D grid.

    Each defect is a blob-like structure created by a stochastic region-growing
    algorithm and labelled with a region identifier.

    Args:
        grid_size (int): Size of the square grid (grid_size x grid_size).
        num_defects (int): Number of defects to generate.
        characteristic_size (float): Approximate radius of each defect, used to compute area.

    Returns:
        List[Tuple[int, int, int]]: List of (x, y, region) tuples representing
        all defect pixels and their associated region labels.
    """
    all_defects = set()  # To avoid overlaps
    result = []

    for defect_idx in range(1, num_defects+1):  # Each defect_idx corresponds to a region in the MuMax simulation
        # Find a non-overlapping seed point
        max_attempts = 1000
        for _ in range(max_attempts):
            cx, cy = random.randint(0, grid_size - 1), random.randint(0, grid_size - 1)
            if (cx, cy) not in all_defects:
                break
        else:
            continue  # Skip this defect if no valid seed found

        # Stores the pixels contained in the defect
        defect = set()
        
        # Stores pixels on the edge of the defect, from which further growth occurs
        frontier = [(cx, cy)]
        defect.add((cx, cy))

        # Some randomness in the defect size about characteristic_size
        target_area = int(np.pi * (characteristic_size * random.uniform(0.5, 1.5)) ** 2)

        while len(defect) < target_area and frontier:
            
            # Pick a random point on the frontier from which to expand
            x, y = random.choice(frontier)
            frontier.remove((x, y))

            for dx, dy in [(0,1), (1,0), (0,-1), (-1,0)]:
                nx, ny = x + dx, y + dy
                if (
                    0 <= nx < grid_size and 0 <= ny < grid_size and
                    (nx, ny) not in defect and (nx, ny) not in all_defects
                ):
                    defect.add((nx, ny))
                    frontier.append((nx, ny))

                    if len(defect) >= target_area:
                        break

        for x, y in defect:
            all_defects.add((x, y))
            result.append((x, y, defect_idx))

    return result


def discretise_magnetisation_from_array(
    m_component: np.ndarray,
    n_bins: int,
    bin_upper_epsilon: float = 1e-5,
    edge_cut: int = 0,
) -> np.ndarray:
    """
    Discretise a preloaded magnetisation array using uniformly spaced edges
    computed from the observed value range.

    Args:
        m_component (np.ndarray): Loaded array of shape (Nx, Ny, N).
        n_bins (int): Number of bins.
        bin_upper_epsilon (float): Small epsilon to include max values in bins.
        edge_cut (int): Number of edge pixels to exclude.

    Returns:
        np.ndarray: Discretised array of shape (Nx-2*edge_cut, Ny-2*edge_cut, N).
    """
    Nx, Ny, N = m_component.shape
    m_component_digitised = np.zeros((Nx - 2*edge_cut, Ny - 2*edge_cut, N), dtype=int)

    values = m_component[edge_cut:Nx-edge_cut, edge_cut:Ny-edge_cut].ravel()
    bin_edges_all = compute_edges(values, n_bins, bin_upper_epsilon=bin_upper_epsilon)

    # Digitise each pixel's time-series using the chosen coarse edges.
    # np.digitize returns 1..len(edges); convert to 0-based and clamp to valid range.
    for i in range(edge_cut, Nx - edge_cut):
        for j in range(edge_cut, Ny - edge_cut):
            m_component_digitised[i - edge_cut, j - edge_cut] = np.clip(
                np.digitize(m_component[i, j], bin_edges_all) - 1,
                0, n_bins - 1
            )

    assert np.unique(m_component_digitised).shape[0] <= n_bins

    return m_component_digitised


def compute_counts_for_edges(values: np.ndarray, edges: np.ndarray, n_bins: int,
                             bin_upper_epsilon: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given a 1D array of values and coarse bin edges, compute the integer counts per bin
    in the same way the discretiser does:
      - Make a copy of edges, bump upper edge by epsilon
      - Digitize values to 0-based indices
      - Clip indices to [0, n_bins-1]
      - Return (counts, edges_used)

    This centralises the digitisation/counting logic so callers don't reimplement it.

    Args:
        values: 1D array of values to histogram
        edges: array-like of length n_bins+1 coarse edges
        n_bins: number of coarse bins
        bin_upper_epsilon: small epsilon added to upper edge to avoid overflow

    Returns:
        counts (ndarray length n_bins), edges_used (ndarray length n_bins+1)
    """
    edges_used = np.asarray(edges, dtype=float).copy()
    edges_used[-1] += bin_upper_epsilon

    idx = np.digitize(values, edges_used) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins)
    return counts, edges_used


def compute_edges(values: np.ndarray, n_bins: int, bin_upper_epsilon: float = 1e-5) -> np.ndarray:
    """
    Compute uniformly spaced edges from a set of values.

    Parameters:
      values: 1D array of samples (e.g. m_component.ravel()).
      n_bins: number of coarse bins.
      bin_upper_epsilon: small epsilon added to the upper edge to avoid np.digitize overflow.

    Returns:
      ndarray of length n_bins+1 containing strictly increasing edges; final edge bumped by epsilon.
    """
    values = np.asarray(values).ravel()
    if values.size == 0:
        raise ValueError("Empty values array passed to compute_edges")

    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax == vmin:
        edges = np.linspace(vmin - 1e-12, vmin + 1e-12, n_bins + 1)
    else:
        edges = np.linspace(vmin, vmax, n_bins + 1)

    # Ensure strictly increasing edges (avoid duplicates due to ties)
    for k in range(1, edges.size):
        if edges[k] <= edges[k-1]:
            edges[k] = edges[k-1] + 1e-12

    # Ensure upper edge slightly above max to avoid overflow in digitize
    edges[-1] = edges[-1] + bin_upper_epsilon

    return edges
