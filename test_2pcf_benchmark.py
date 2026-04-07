#!/usr/bin/env python3
"""Benchmark 2-point correlation implementations."""

import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def jax_2pcf(positions, r_max=100.0, dr=1.0, smooth_window=3):
    """Current JAX implementation."""
    N = positions.shape[0]

    diff = positions[:, None, :] - positions[None, :, :]
    distances = jnp.linalg.norm(diff, axis=-1)

    mask = jnp.triu(jnp.ones((N, N)), k=1)
    dist_flat = jnp.where(mask > 0, distances, 0.0).flatten()
    n_pairs = jnp.sum(mask)

    bins = jnp.arange(0, r_max + dr, dr)
    r_centers = bins[:-1] + dr / 2.0

    observed_pairs, _ = jnp.histogram(dist_flat, bins=bins)

    min_x, max_x = jnp.min(positions[:, 0]), jnp.max(positions[:, 0])
    min_y, max_y = jnp.min(positions[:, 1]), jnp.max(positions[:, 1])
    Lx = max_x - min_x
    Ly = max_y - min_y

    total_pairs = N * (N - 1) / 2.0
    pdf_r = (4.0 * r_centers / (Lx**2 * Ly**2)) * (
        jnp.pi * Lx * Ly / 2.0 - (Lx + Ly) * r_centers + 0.5 * r_centers**2
    )
    expected_pairs = total_pairs * pdf_r * dr

    expected_safe = jnp.where(expected_pairs > 0, expected_pairs, 1.0)
    c2p_raw = jnp.where(expected_pairs > 0, (observed_pairs / expected_safe) - 1.0, 0.0)

    kernel = jnp.ones(smooth_window) / smooth_window
    c2p_smoothed = jnp.convolve(c2p_raw, kernel, mode="same")

    return c2p_smoothed


def scipy_2pcf(positions, r_max=100.0, dr=1.0, smooth_window=3):
    """Scipy-based implementation using pdist."""
    from scipy.spatial.distance import pdist, squareform
    from scipy.ndimage import convolve1d

    N = positions.shape[0]

    # Compute pairwise distances
    distances = squareform(pdist(positions, metric="euclidean"))

    # Upper triangular (exclude diagonal)
    mask = np.triu(np.ones((N, N)), k=1)
    dist_flat = distances[mask > 0]

    # Histogram
    bins = np.arange(0, r_max + dr, dr)
    observed_pairs, _ = np.histogram(dist_flat, bins=bins)

    # Bounding box
    min_x, max_x = np.min(positions[:, 0]), np.max(positions[:, 0])
    min_y, max_y = np.min(positions[:, 1]), np.max(positions[:, 1])
    Lx = max_x - min_x
    Ly = max_y - min_y

    total_pairs = N * (N - 1) / 2.0
    r_centers = bins[:-1] + dr / 2.0

    pdf_r = (4.0 * r_centers / (Lx**2 * Ly**2)) * (
        np.pi * Lx * Ly / 2.0 - (Lx + Ly) * r_centers + 0.5 * r_centers**2
    )
    expected_pairs = total_pairs * pdf_r * dr

    expected_safe = np.where(expected_pairs > 0, expected_pairs, 1.0)
    c2p_raw = np.where(expected_pairs > 0, (observed_pairs / expected_safe) - 1.0, 0.0)

    # Smoothing
    kernel = np.ones(smooth_window) / smooth_window
    c2p_smoothed = convolve1d(c2p_raw, kernel, mode="constant")

    return c2p_smoothed


def scipy_2pcf_cKDTree(positions, r_max=100.0, dr=1.0, smooth_window=3):
    """Scipy-based using cKDTree for efficient neighbor counting."""
    from scipy.spatial import cKDTree
    import numpy as np

    N = positions.shape[0]

    # Build tree once
    tree = cKDTree(positions)

    # Count pairs in each radial bin
    bins = np.arange(0, r_max + dr, dr)
    observed_pairs = np.zeros(len(bins) - 1)

    # For each point, count neighbors in bins
    for i, center in enumerate(bins[:-1]):
        inner = center
        outer = center + dr
        # Count pairs within [inner, outer)
        count = (
            tree.count_neighbors(tree, [outer])[0]
            - tree.count_neighbors(tree, [inner])[0]
        )
        # Divide by 2 (each pair counted twice)
        observed_pairs[i] = count // 2

    # Bounding box
    min_x, max_x = np.min(positions[:, 0]), np.max(positions[:, 0])
    min_y, max_y = np.min(positions[:, 1]), np.max(positions[:, 1])
    Lx = max_x - min_x
    Ly = max_y - min_y

    total_pairs = N * (N - 1) / 2.0
    r_centers = bins[:-1] + dr / 2.0

    pdf_r = (4.0 * r_centers / (Lx**2 * Ly**2)) * (
        np.pi * Lx * Ly / 2.0 - (Lx + Ly) * r_centers + 0.5 * r_centers**2
    )
    expected_pairs = total_pairs * pdf_r * dr

    expected_safe = np.where(expected_pairs > 0, expected_pairs, 1.0)
    c2p_raw = np.where(expected_pairs > 0, (observed_pairs / expected_safe) - 1.0, 0.0)

    # Smoothing
    kernel = np.ones(smooth_window) / smooth_window
    c2p_smoothed = np.convolve(c2p_raw, kernel, mode="same")

    return c2p_smoothed


if __name__ == "__main__":
    # Test with different cell counts
    for n_cells in [1000, 3000, 5000, 7000]:
        print(f"\n=== N = {n_cells} cells ===")

        # Generate random cell positions
        np.random.seed(42)
        positions_np = np.random.uniform(0, 1000, (n_cells, 2))

        # Warm up JIT
        _ = jax_2pcf(jnp.array(positions_np[:100]))

        # JAX timing
        positions_jax = jnp.array(positions_np)
        start = time.perf_counter()
        result_jax = jax_2pcf(positions_jax)
        jax.block_until_ready(result_jax)
        jax_time = time.perf_counter() - start
        print(f"JAX (pairwise):     {jax_time:.3f}s")

        # SciPy pdist timing
        start = time.perf_counter()
        result_scipy = scipy_2pcf(positions_np)
        scipy_time = time.perf_counter() - start
        print(f"SciPy (pdist):      {scipy_time:.3f}s")

        # SciPy cKDTree timing
        start = time.perf_counter()
        result_ckdtree = scipy_2pcf_cKDTree(positions_np)
        ckdtree_time = time.perf_counter() - start
        print(f"SciPy (cKDTree):    {ckdtree_time:.3f}s")

        print(f"Speedup (pdist):    {jax_time / scipy_time:.2f}x")
        print(f"Speedup (cKDTree):  {jax_time / ckdtree_time:.2f}x")
