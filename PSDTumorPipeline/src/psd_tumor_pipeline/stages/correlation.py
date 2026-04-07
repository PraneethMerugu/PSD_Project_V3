"""Correlation stages for analyzing spatial clustering."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from psd_tumor_pipeline.types import (
    CorrelationConfig,
    CorrelationOutput,
    CellPositions,
    typechecker,
)

# Enable x64 mode for accurate computations
import jax

jax.config.update("jax_enable_x64", True)


def _scipy_cKDTree_counts(positions: np.ndarray, r_max: float, dr: float) -> np.ndarray:
    """Vectorized scipy cKDTree implementation for pair counting."""
    from scipy.spatial import cKDTree

    tree = cKDTree(positions)
    bins = np.arange(0, r_max + dr, dr)
    counts = tree.count_neighbors(tree, bins[1:]) - tree.count_neighbors(tree, bins[:-1])
    return (counts // 2).astype(np.float64)


class TwoPointCorrelation(eqx.Module):
    """Computes the grid-free 2-point correlation function for spatial point patterns."""

    config: CorrelationConfig = eqx.field(static=True)

    def __init__(self, config: CorrelationConfig | None = None):
        super().__init__()
        self.config = config if config is not None else CorrelationConfig()

    @eqx.filter_jit
    @typechecker
    def __call__(self, positions: CellPositions) -> CorrelationOutput:
        """Compute the 2-point correlation function using scipy cKDTree."""
        N = positions.shape[0]

        n_bins = int(np.ceil(self.config.r_max / self.config.dr))

        def count_pairs(pos):
            return _scipy_cKDTree_counts(pos, self.config.r_max, self.config.dr)

        observed_pairs = jax.pure_callback(
            count_pairs,
            jnp.zeros(n_bins, dtype=jnp.float64),
            positions,
        )

        bins = jnp.arange(0, self.config.r_max + self.config.dr, self.config.dr)
        r_centers = bins[:-1] + self.config.dr / 2.0

        min_x, max_x = jnp.min(positions[:, 0]), jnp.max(positions[:, 0])
        min_y, max_y = jnp.min(positions[:, 1]), jnp.max(positions[:, 1])
        Lx = max_x - min_x
        Ly = max_y - min_y

        total_pairs = N * (N - 1) / 2.0

        pdf_r = (4.0 * r_centers / (Lx**2 * Ly**2)) * (
            jnp.pi * Lx * Ly / 2.0 - (Lx + Ly) * r_centers + 0.5 * r_centers**2
        )
        expected_pairs = total_pairs * pdf_r * self.config.dr

        expected_safe = jnp.where(expected_pairs > 0, expected_pairs, 1.0)
        c2p_raw = jnp.where(expected_pairs > 0, (observed_pairs / expected_safe) - 1.0, 0.0)

        kernel = jnp.ones(self.config.smooth_window) / self.config.smooth_window
        c2p_smoothed = jnp.convolve(c2p_raw, kernel, mode="same")

        V = Lx * Ly

        return CorrelationOutput(
            r_centers=r_centers,
            c2p_smoothed=c2p_smoothed,
            volume_estimate=jnp.array(V),
        )
