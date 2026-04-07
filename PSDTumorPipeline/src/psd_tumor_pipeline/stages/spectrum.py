"""Power spectral density calculations."""

import equinox as eqx
import jax
import jax.numpy as jnp
import scipy.special

from psd_tumor_pipeline.types import (
    SpectrumConfig,
    SpectrumOutput,
    CorrelationOutput,
    CellPositions,
    WaveNumbers,
    PSDValues,
    FloatScalar,
    typechecker,
)

# Enable x64 mode for accurate computations
jax.config.update("jax_enable_x64", True)


class EmpiricalPSDComputer(eqx.Module):
    """Computes empirical power spectral density from 2-point correlation function."""

    config: SpectrumConfig = eqx.field(static=True)

    def __init__(self, config: SpectrumConfig | None = None):
        super().__init__()
        self.config = config if config is not None else SpectrumConfig()

    @eqx.filter_jit
    @typechecker
    def __call__(
        self,
        corr_output: CorrelationOutput,
        positions: CellPositions,
    ) -> SpectrumOutput:
        """Compute empirical PSD from 2pCF via 3D isotropic Fourier transform."""
        k_values = jnp.geomspace(
            self.config.k_min,
            self.config.k_max,
            self.config.num_k,
        )

        V = corr_output.volume_estimate
        n = positions.shape[0] / V
        dr = (
            corr_output.r_centers[1] - corr_output.r_centers[0]
            if len(corr_output.r_centers) > 1
            else 1.0
        )

        M = corr_output.c2p_smoothed.shape[0]
        full_window = jnp.hamming(2 * M)
        half_window = full_window[M:]
        c2p_windowed = corr_output.c2p_smoothed * half_window

        kr_matrix = k_values[:, None] * corr_output.r_centers[None, :]
        j0_matrix = jax.pure_callback(
            lambda x: scipy.special.j0(x).astype(x.dtype),
            jax.ShapeDtypeStruct(kr_matrix.shape, kr_matrix.dtype),
            kr_matrix,
        )

        integrand_matrix = (
            c2p_windowed[None, :] * j0_matrix * 2.0 * jnp.pi * corr_output.r_centers[None, :]
        )
        integral_values = jnp.sum(integrand_matrix * dr, axis=1) / V
        shot_noise = 1.0 / (n * V)
        P_k = integral_values + shot_noise

        return SpectrumOutput(
            k_values=k_values,
            empirical_psd=P_k,
            cell_density=jnp.array(n),
        )


@typechecker
def analytical_psd(
    k: WaveNumbers,
    gamma: float | FloatScalar,
    D: float | FloatScalar,
    P0: float | FloatScalar,
    delta_t: float = 1.0,
    eps: float = 1e-7,
) -> PSDValues:
    """Compute analytical PSD from R-D equation parameters.

    Implements Equation 7 from the paper:
    P(k) = P0^2 * ((exp((gamma - k^2*D)*dt) - 1) / ((gamma - k^2*D)*dt))^2
    """
    gamma = jnp.asarray(gamma)
    D = jnp.asarray(D)
    P0 = jnp.asarray(P0)

    u = (gamma - (k**2) * D) * delta_t
    safe_u = jnp.where(jnp.abs(u) < eps, 1.0, u)
    ratio = jnp.where(jnp.abs(u) < eps, 1.0 + safe_u / 2.0, jnp.expm1(safe_u) / safe_u)

    return (P0**2) * (ratio**2)
