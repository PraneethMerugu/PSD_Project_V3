"""Multi-ROI PSD averaging stage."""

import equinox as eqx
import jax
import jax.numpy as jnp

from psd_tumor_pipeline.types import (
    PSDValues,
    PSDStack,
    typechecker,
)

# Enable x64 mode for accurate computations
jax.config.update("jax_enable_x64", True)


class MeanPSDAverage(eqx.Module):
    """Averages a stack of per-ROI empirical PSDs into a single mean PSD.

    Implements the paper's approach of computing PSD for each of the 3 T-ROIs
    per patient independently and then fitting the R-D equation to the
    *average* PSD (Fig. 4 in Pasetto et al., 2024).
    """

    @eqx.filter_jit
    @typechecker
    def __call__(self, psd_stack: PSDStack) -> PSDValues:
        """Compute mean PSD across all ROIs.

        Args:
            psd_stack: Array of shape [n_roi, k] — one empirical PSD per ROI.

        Returns:
            Mean PSD of shape [k].
        """
        return jnp.mean(psd_stack, axis=0)
