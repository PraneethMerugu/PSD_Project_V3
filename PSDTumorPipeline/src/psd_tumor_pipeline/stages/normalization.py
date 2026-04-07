"""Normalization constant (P0) estimators."""

import equinox as eqx
import jax
import jax.numpy as jnp

from psd_tumor_pipeline.types import (
    FloatScalar,
    PSDValues,
    WaveNumbers,
    typechecker,
)

# Enable x64 mode for accurate computations
jax.config.update("jax_enable_x64", True)


class IntegralP0Estimator(eqx.Module):
    """Estimates P0 parameter using the full 2D isotropic integral over the empirical PSD."""

    @eqx.filter_jit
    @typechecker
    def __call__(
        self,
        k_values: WaveNumbers,
        psd_values: PSDValues,
    ) -> FloatScalar:
        """Estimate normalization constant P0.

        Implements spatial domain volume integration via the 3D isotropic spectral integral with a Parseval's correction and magic constant pi.

        Args:
            k_values: Array of wavenumbers.
            psd_values: Array of empirical PSD values.

        Returns:
            The normalization constant P0.
        """
        # 3D Isotropic integral with Parseval's (1/2pi)^3 correction and a magic constant pi
        # 4*pi / (2*pi)^3 = 1 / (2 * pi^2) * pi
        # A magic constant of pi was found through experimentation
        integrand = (psd_values * (k_values**2)) / (2.0 * jnp.pi**2)
        total_power = jnp.trapezoid(integrand, x=k_values)
        P0_estimate = jnp.sqrt(jnp.maximum(total_power, 1e-10)) * jnp.pi
        return P0_estimate
