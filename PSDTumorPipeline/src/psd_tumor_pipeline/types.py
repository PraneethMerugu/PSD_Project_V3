"""Type definitions and typed stage outputs for the PSD Tumor Pipeline."""

from typing import TypeAlias, Any
import equinox as eqx
from beartype import beartype
from jaxtyping import Array, Float, Int, Bool

# =============================================================================
# Scalar Types
# =============================================================================
FloatScalar: TypeAlias = Float[Array, ""]
IntScalar: TypeAlias = Int[Array, ""]
BoolScalar: TypeAlias = Bool[Array, ""]

# =============================================================================
# Vector & Matrix Types
# =============================================================================
FloatVector: TypeAlias = Float[Array, "n"]
WaveNumbers: TypeAlias = Float[Array, "k"]
PSDValues: TypeAlias = Float[Array, "k"]
PSDStack: TypeAlias = Float[Array, "n_roi k"]  # stacked per-ROI PSDs for averaging
Distances: TypeAlias = Float[Array, "m"]
CorrelationValues: TypeAlias = Float[Array, "m"]

CellPositions: TypeAlias = Float[Array, "n 2"]
ROICellPositions: TypeAlias = list  # list[CellPositions], one per ROI
FitParameters: TypeAlias = Float[Array, "2"]
DensityField: TypeAlias = Float[Array, "h w"]


# =============================================================================
# Configuration Modules (Equinox)
# =============================================================================
@beartype
class SyntheticConfig(eqx.Module):
    grid_size: tuple[int, int] = eqx.field(static=True, default=(512, 512))
    resolution: float = eqx.field(static=True, default=1.0)
    rho_0_rate: float = eqx.field(static=True, default=1e-3)


@beartype
class CorrelationConfig(eqx.Module):
    r_max: float = eqx.field(static=True, default=100.0)
    dr: float = eqx.field(static=True, default=1.0)
    smooth_window: int = eqx.field(static=True, default=3)


@beartype
class SpectrumConfig(eqx.Module):
    delta_t: float = eqx.field(static=True, default=1.0)
    eps: float = eqx.field(static=True, default=1e-7)
    k_min: float = eqx.field(static=True, default=0.01)
    k_max: float = eqx.field(static=True, default=10.0)
    num_k: int = eqx.field(static=True, default=100)


@beartype
class OptimizationConfig(eqx.Module):
    max_steps: int = eqx.field(static=True, default=1000)
    tol: float = eqx.field(static=True, default=1e-6)
    # Sigmoid bounds for gamma (proliferation rate)
    gamma_min: float = eqx.field(static=True, default=0.5)
    gamma_max: float = eqx.field(static=True, default=4.0)
    # Sigmoid bounds for D (diffusion coefficient)
    D_min: float = eqx.field(static=True, default=0.5)
    D_max: float = eqx.field(static=True, default=4.0)


# =============================================================================
# Typed Stage Outputs
# =============================================================================
class GenerationOutput(eqx.Module):
    cell_positions: CellPositions
    density_field: DensityField
    volume: FloatScalar
    metadata: dict[str, Any] = eqx.field(static=True)


class CorrelationOutput(eqx.Module):
    r_centers: Distances
    c2p_smoothed: CorrelationValues
    volume_estimate: FloatScalar


class SpectrumOutput(eqx.Module):
    k_values: WaveNumbers
    empirical_psd: PSDValues
    cell_density: FloatScalar


class FitResult(eqx.Module):
    params: FitParameters
    loss: FloatScalar
    converged: BoolScalar
    P0: FloatScalar
    metadata: dict[str, Any] = eqx.field(static=True)


# Type Checker Decorator
typechecker = beartype
