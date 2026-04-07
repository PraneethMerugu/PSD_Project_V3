"""Protocol definitions for PSD Tumor Pipeline stages.

These runtime-checkable protocols define the expected interface for each stage
of the pipeline, allowing for interchangeable, duck-typed implementations.
"""

from typing import Protocol, runtime_checkable
from jaxtyping import PRNGKeyArray

from psd_tumor_pipeline.types import (
    GenerationOutput,
    CorrelationOutput,
    SpectrumOutput,
    FitResult,
    CellPositions,
    WaveNumbers,
    PSDValues,
    PSDStack,
    FloatScalar,
)

@runtime_checkable
class Generator(Protocol):
    """Produces initial cell distributions."""
    def __call__(
        self,
        key: PRNGKeyArray,
        gamma: float,
        D: float,
        t: float,
    ) -> GenerationOutput:
        ...

@runtime_checkable
class CorrelationComputer(Protocol):
    """Computes two-point correlation function from cell positions."""
    def __call__(self, positions: CellPositions) -> CorrelationOutput:
        ...

@runtime_checkable
class SpectrumComputer(Protocol):
    """Computes empirical power spectral density."""
    def __call__(
        self,
        corr_output: CorrelationOutput,
        positions: CellPositions
    ) -> SpectrumOutput:
        ...

@runtime_checkable
class Normalizer(Protocol):
    """Estimates the P0 normalization parameter from PSD."""
    def __call__(self, k_values: WaveNumbers, psd_values: PSDValues) -> FloatScalar:
        ...

@runtime_checkable
class Fitter(Protocol):
    """Fits reaction-diffusion parameters to empirical PSD."""
    def fit(self, empirical_psd: PSDValues, k_values: WaveNumbers) -> FitResult:
        ...


@runtime_checkable
class PSDAverage(Protocol):
    """Averages a stack of per-ROI empirical PSDs into a single PSD."""
    def __call__(self, psd_stack: PSDStack) -> PSDValues:
        ...
