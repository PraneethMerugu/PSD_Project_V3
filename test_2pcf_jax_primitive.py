#!/usr/bin/env python3
"""Benchmark optimized 2-point correlation implementations."""

import time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.spatial import cKDTree

jax.config.update("jax_enable_x64", True)


def cKDTree_count_neighbors(positions, r_max, dr):
    """Original cKDTree implementation (loop over bins)."""
    tree = cKDTree(positions)
    bins = np.arange(0, r_max + dr, dr)
    observed_pairs = np.zeros(len(bins) - 1)
    for i in range(len(bins) - 1):
        inner = bins[i]
        outer = bins[i] + dr
        count = (
            tree.count_neighbors(tree, [outer])[0]
            - tree.count_neighbors(tree, [inner])[0]
        )
        observed_pairs[i] = count // 2
    return observed_pairs


def cKDTree_vectorized(positions, r_max, dr):
    """Optimized cKDTree - single query for all bins."""
    tree = cKDTree(positions)
    bins = np.arange(0, r_max + dr, dr)
    counts = tree.count_neighbors(tree, bins[1:]) - tree.count_neighbors(
        tree, bins[:-1]
    )
    return (counts // 2).astype(np.float64)


def numpy_2pcf(positions, r_max=100.0, dr=1.0, smooth_window=3):
    """Pure numpy version."""
    N = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    mask = np.triu(np.ones((N, N)), k=1)
    dist_flat = distances[mask > 0]
    bins = np.arange(0, r_max + dr, dr)
    observed_pairs, _ = np.histogram(dist_flat, bins=bins)
    min_x, max_x = np.min(positions[:, 0]), np.max(positions[:, 0])
    min_y, max_y = np.min(positions[:, 1]), np.max(positions[:, 1])
    Lx, Ly = max_x - min_x, max_y - min_y
    total_pairs = N * (N - 1) / 2.0
    r_centers = bins[:-1] + dr / 2.0
    pdf_r = (4.0 * r_centers / (Lx**2 * Ly**2)) * (
        np.pi * Lx * Ly / 2.0 - (Lx + Ly) * r_centers + 0.5 * r_centers**2
    )
    expected_pairs = total_pairs * pdf_r * dr
    expected_safe = np.where(expected_pairs > 0, expected_pairs, 1.0)
    c2p_raw = np.where(expected_pairs > 0, (observed_pairs / expected_safe) - 1.0, 0.0)
    kernel = np.ones(smooth_window) / smooth_window
    c2p_smoothed = np.convolve(c2p_raw, kernel, mode="same")
    return c2p_smoothed


def jax_2pcf(positions, r_max=100.0, dr=1.0, smooth_window=3):
    """Current JAX implementation."""
    N = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]
    distances = jnp.linalg.norm(diff, axis=-1)
    mask = jnp.triu(jnp.ones((N, N)), k=1)
    dist_flat = jnp.where(mask > 0, distances, 0.0).flatten()
    bins = jnp.arange(0, r_max + dr, dr)
    r_centers = bins[:-1] + dr / 2.0
    observed_pairs, _ = jnp.histogram(dist_flat, bins=bins)
    min_x, max_x = jnp.min(positions[:, 0]), jnp.max(positions[:, 0])
    min_y, max_y = jnp.min(positions[:, 1]), jnp.max(positions[:, 1])
    Lx, Ly = max_x - min_x, max_y - min_y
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


if __name__ == "__main__":
    print("Testing optimized implementations...")

    for n_cells in [1000, 3000, 5000, 7000]:
        r_max, dr = 100.0, 1.0
        np.random.seed(42)
        positions = np.random.uniform(0, 1000, (n_cells, 2))

        print(f"\n=== N = {n_cells} cells ===")

        # Warm up
        _ = jax_2pcf(jnp.array(positions[:100]))

        # 1. NumPy
        start = time.perf_counter()
        result_numpy = numpy_2pcf(positions)
        t_numpy = time.perf_counter() - start
        print(f"NumPy (pairwise):        {t_numpy:.3f}s")

        # 2. JAX JIT
        positions_jax = jnp.array(positions)
        start = time.perf_counter()
        result_jax = jax_2pcf(positions_jax)
        jax.block_until_ready(result_jax)
        t_jax = time.perf_counter() - start
        print(f"JAX JIT (pairwise):      {t_jax:.3f}s")

        # 3. SciPy cKDTree (original loop)
        start = time.perf_counter()
        result_scipy = cKDTree_count_neighbors(positions, r_max, dr)
        t_scipy = time.perf_counter() - start
        print(f"SciPy cKDTree (loop):    {t_scipy:.3f}s")

        # 4. SciPy cKDTree (vectorized)
        start = time.perf_counter()
        result_vec = cKDTree_vectorized(positions, r_max, dr)
        t_vec = time.perf_counter() - start
        print(f"SciPy cKDTree (vectorized): {t_vec:.3f}s")

        # 5. pure_callback with vectorized
        def callback_vec(positions_arr):
            return cKDTree_vectorized(positions_arr, r_max, dr).astype(np.float64)

        n_bins = int(np.ceil(r_max / dr))
        start = time.perf_counter()
        result_cb = jax.pure_callback(callback_vec, jnp.zeros(n_bins), positions_jax)
        jax.block_until_ready(result_cb)
        t_cb = time.perf_counter() - start
        print(f"pure_callback (vectorized): {t_cb:.3f}s")

        # Verify correctness - vectorized vs loop should be exact
        diff = np.abs(result_scipy - result_vec)
        max_err = np.max(diff)
        print(f"\nVectorized vs Loop error: {max_err:.2e} (should be 0)")

        print(f"\nSpeedups vs JAX pairwise:")
        print(f"  cKDTree (loop):       {t_jax / t_scipy:.2f}x")
        print(f"  cKDTree (vectorized): {t_jax / t_vec:.2f}x")
        print(f"  pure_callback:        {t_jax / t_cb:.2f}x")
