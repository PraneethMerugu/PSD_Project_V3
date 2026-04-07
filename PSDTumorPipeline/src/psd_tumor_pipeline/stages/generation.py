"""Data generation stages for forming cell distributions."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray

from psd_tumor_pipeline.types import (
    SyntheticConfig,
    GenerationOutput,
    CellPositions,
    DensityField,
    FloatScalar,
    typechecker,
)

# Enable x64 mode for accurate computations
jax.config.update("jax_enable_x64", True)


class SyntheticGenerator(eqx.Module):
    """Generates synthetic 2D tumor biopsy snapshots."""

    config: SyntheticConfig = eqx.field(static=True)

    def __init__(self, config: SyntheticConfig | None = None):
        super().__init__()
        self.config = config if config is not None else SyntheticConfig()

    @typechecker
    def __call__(
        self,
        key: PRNGKeyArray,
        gamma: float,
        D: float,
        t: float,
    ) -> GenerationOutput:
        """Generate synthetic biopsy data."""
        seed_key, sample_key = jax.random.split(key)

        initial_seeds = jax.random.poisson(
            seed_key, self.config.rho_0_rate, shape=self.config.grid_size
        )

        density_field = self._apply_rd_kernel(initial_seeds, gamma, D, t)
        cell_positions = self._sample_cells(sample_key, density_field)
        volume = self._compute_volume()

        return GenerationOutput(
            cell_positions=cell_positions,
            density_field=density_field,
            volume=volume,
            metadata={
                "grid_size": self.config.grid_size,
                "resolution": self.config.resolution,
                "rho_0_rate": self.config.rho_0_rate,
                "gamma": gamma,
                "D": D,
                "t": t,
                "backend": "synthetic",
            },
        )

    @eqx.filter_jit
    def _apply_rd_kernel(
        self,
        initial_seeds: jnp.ndarray,
        gamma: float,
        D: float,
        t: float,
    ) -> DensityField:
        grid_h, grid_w = self.config.grid_size

        # Compute the 2D spatial frequencies (wavenumbers) for the grid
        kx = jnp.fft.fftfreq(grid_h, d=self.config.resolution) * 2 * jnp.pi
        ky = jnp.fft.fftfreq(grid_w, d=self.config.resolution) * 2 * jnp.pi
        KX, KY = jnp.meshgrid(kx, ky, indexing="ij")
        K2 = KX**2 + KY**2  # k^2 = kx^2 + ky^2

        # Compute the continuous time-averaged transfer function H(k)
        # Mathematically: H(k) = (1/t) * integral_0^t exp((gamma - k^2 * D) * tau) d_tau
        # Which evaluates to: (exp((gamma - k^2 * D) * t) - 1) / ((gamma - k^2 * D) * t)

        u = (gamma - K2 * D) * t
        eps = 1e-7

        # We safely handle the singularity where u approaches 0 (using Taylor expansion)
        safe_u = jnp.where(jnp.abs(u) < eps, 1.0, u)
        H_k = jnp.where(jnp.abs(u) < eps, 1.0 + safe_u / 2.0, jnp.expm1(safe_u) / safe_u)

        # Transform the initial random seeds into frequency space
        fft_seeds = jnp.fft.fft2(initial_seeds)

        # Apply the time-averaged transfer function and inverse transform back to spatial domain
        density_field = jnp.real(jnp.fft.ifft2(fft_seeds * H_k))
        density_field = jnp.maximum(density_field, 0.0)

        return density_field

    def _sample_cells(
        self,
        key: PRNGKeyArray,
        density_field: DensityField,
    ) -> CellPositions:
        poisson_key, jitter_key = jax.random.split(key)
        final_cells_grid = jax.random.poisson(poisson_key, density_field)
        x_idx, y_idx = jnp.nonzero(final_cells_grid, size=density_field.size)
        counts = final_cells_grid[x_idx, y_idx]

        x_repeated = jnp.repeat(x_idx, counts)
        y_repeated = jnp.repeat(y_idx, counts)

        grid_h, grid_w = self.config.grid_size
        physical_x = (x_repeated - grid_h / 2) * self.config.resolution
        physical_y = (y_repeated - grid_w / 2) * self.config.resolution

        # Add continuous uniform jitter backward/forward bounded by resolution / 2
        total_cells = physical_x.shape[0]
        jitter = jax.random.uniform(
            jitter_key, 
            shape=(total_cells, 2), 
            minval=-self.config.resolution / 2.0, 
            maxval=self.config.resolution / 2.0
        )
        
        physical_x += jitter[:, 0]
        physical_y += jitter[:, 1]

        cell_positions = jnp.column_stack((physical_x, physical_y))
        return cell_positions

    def _compute_volume(self) -> FloatScalar:
        grid_h, grid_w = self.config.grid_size
        Lx = grid_h * self.config.resolution
        Ly = grid_w * self.config.resolution
        return jnp.array(Lx * Ly)
