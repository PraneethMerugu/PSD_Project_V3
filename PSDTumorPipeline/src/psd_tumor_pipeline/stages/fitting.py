"""Parameter fitting using Optimistix with sigmoid-bounded parameterization.

Design:
  - P0 is estimated once from the empirical PSD by normalization.py (IntegralP0Estimator)
    and injected into the fitter via pipeline.py before calling fit().
  - The residual is: log(empirical_psd) - log(analytical_psd(k, gamma, D, P0=self.P0))
    Log-space residual gives equal weight to all scales of the PSD.
  - Only gamma and D are free parameters; the optimizer works in unconstrained
    sigmoid-space and decoded values are always in [min, max].

Sigmoid reparameterization:
    p = p_min + (p_max - p_min) * sigmoid(x)   [decode: solver space → param space]
    x = logit((p - p_min) / (p_max - p_min))   [encode: used only for initial guess]
"""

from typing import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx

from psd_tumor_pipeline.types import (
    OptimizationConfig,
    FitResult,
    FitParameters,
    PSDValues,
    WaveNumbers,
    FloatScalar,
    typechecker,
)
from psd_tumor_pipeline.stages.spectrum import analytical_psd

# Enable x64 mode for accurate computations
jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Sigmoid helpers
# ---------------------------------------------------------------------------


@jax.jit
def _sigmoid(x: jnp.ndarray) -> jnp.ndarray:
    """Numerically stable sigmoid."""
    return jax.nn.sigmoid(x)


@jax.jit
def _encode(p: float, lo: float, hi: float) -> jnp.ndarray:
    """Map p ∈ [lo, hi] → unconstrained real via logit.

    Used only to compute the initial guess in solver space.
    Clamps p away from the boundaries to avoid log(0).
    """
    eps = 1e-4
    u = jnp.clip((p - lo) / (hi - lo), eps, 1.0 - eps)
    return jnp.log(u / (1.0 - u))  # logit


@jax.jit
def _decode(x: jnp.ndarray, lo: float, hi: float) -> jnp.ndarray:
    """Map unconstrained real x → p ∈ [lo, hi] via sigmoid."""
    return lo + (hi - lo) * _sigmoid(x)


# ---------------------------------------------------------------------------
# Fitter
# ---------------------------------------------------------------------------


class OptimistixFitter(eqx.Module):
    """Fits reaction-diffusion parameters using sigmoid-bounded Levenberg-Marquardt.

    P0 is estimated externally by normalization.py and injected before calling fit().
    Both gamma and D are constrained to [config.gamma_min, config.gamma_max] and
    [config.D_min, config.D_max] (default 0.5–4.0 each) via sigmoid decode.

    Residual: empirical_psd - analytical_psd(k, gamma, D, P0=self.P0)
    No normalization applied to either side.
    """

    config: OptimizationConfig = eqx.field(static=True)
    P0: FloatScalar

    def __init__(
        self,
        P0: FloatScalar,
        config: OptimizationConfig | None = None,
    ):
        super().__init__()
        self.config = config if config is not None else OptimizationConfig()
        self.P0 = P0

    @typechecker
    def fit(self, empirical_psd: PSDValues, k_values: WaveNumbers) -> FitResult:
        """Fit gamma and D to match empirical PSD.

        P0 is fixed to self.P0 (pre-estimated from the empirical PSD integral).
        The residual compares the raw empirical PSD against the analytical PSD
        evaluated with the fixed P0 — no normalization on either side.
        """
        # Guard: empty PSD
        eps = 1e-10
        if jnp.max(empirical_psd) < eps:
            return FitResult(
                params=jnp.array([self.config.gamma_min, self.config.D_min]),
                loss=jnp.inf,
                converged=jnp.array(False),
                P0=self.P0,
                metadata={"error": "Empty or zero empirical PSD"},
            )

        # P0 fixed from normalization stage — capture for closure
        P0_fixed = self.P0

        residual_fn = self._make_residual_function(k_values, empirical_psd, P0_fixed)

        # Initial guess: midpoint of each parameter's range, encoded to logit-space
        gamma_init = (self.config.gamma_min + self.config.gamma_max) / 2.0
        D_init = (self.config.D_min + self.config.D_max) / 2.0
        y0 = jnp.array(
            [
                _encode(gamma_init, self.config.gamma_min, self.config.gamma_max),
                _encode(D_init, self.config.D_min, self.config.D_max),
            ]
        )

        solver = optx.LevenbergMarquardt(
            rtol=self.config.tol,
            atol=self.config.tol,
        )

        try:
            result = optx.least_squares(
                fn=residual_fn,
                solver=solver,
                y0=y0,
                max_steps=self.config.max_steps,
                throw=False,
            )

            # Decode from logit-space back to [min, max]
            fitted_gamma = _decode(result.value[0], self.config.gamma_min, self.config.gamma_max)
            fitted_D = _decode(result.value[1], self.config.D_min, self.config.D_max)
            fitted_params = jnp.array([fitted_gamma, fitted_D])

            final_residuals = residual_fn(result.value)
            final_loss = jnp.mean(final_residuals**2)

            return FitResult(
                params=fitted_params,
                loss=final_loss,
                converged=result.result == optx.RESULTS.successful,
                P0=P0_fixed,
                metadata={
                    "num_steps": int(result.stats["num_steps"]),
                    "backend": "optimistix",
                    "parameterization": "sigmoid",
                    "gamma_bounds": [self.config.gamma_min, self.config.gamma_max],
                    "D_bounds": [self.config.D_min, self.config.D_max],
                    "optimistix_result": str(result.result),
                },
            )

        except Exception as e:
            return FitResult(
                params=jnp.array([gamma_init, D_init]),
                loss=jnp.inf,
                converged=jnp.array(False),
                P0=P0_fixed,
                metadata={"error": str(e), "backend": "optimistix"},
            )

    def _make_residual_function(
        self,
        k_values: WaveNumbers,
        empirical_psd: PSDValues,
        P0: FloatScalar,
    ) -> Callable[[FitParameters], PSDValues]:
        """Build the residual closure using log-space residual.

        Log-space residual gives equal weight to all scales of the PSD,
        which is crucial for accurate parameter estimation across the
        full range of wavenumbers.

        P0 is fixed — only gamma and D are optimized.
        """
        gamma_min = self.config.gamma_min
        gamma_max = self.config.gamma_max
        D_min = self.config.D_min
        D_max = self.config.D_max
        safe_eps = 1e-8

        # Pre-compute log empirical
        log_emp = jnp.log(jnp.maximum(empirical_psd, safe_eps))

        def residual_fn(encoded_params: FitParameters, args=None) -> PSDValues:
            # Decode sigmoid-space → bounded parameter space
            gamma = _decode(encoded_params[0], gamma_min, gamma_max)
            D = _decode(encoded_params[1], D_min, D_max)

            ana_psd = analytical_psd(
                k=k_values,
                gamma=gamma,
                D=D,
                P0=P0,  # fixed from normalization.py — not a free variable
            )

            log_ana = jnp.log(jnp.maximum(ana_psd, safe_eps))
            return log_emp - log_ana

        return residual_fn
