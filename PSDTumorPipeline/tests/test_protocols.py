"""Test that implementations fulfill their protocols."""

from psd_tumor_pipeline.protocols import (
    Generator,
    CorrelationComputer,
    SpectrumComputer,
    Normalizer,
    Fitter,
)
from psd_tumor_pipeline.stages.generation import SyntheticGenerator
from psd_tumor_pipeline.stages.correlation import TwoPointCorrelation
from psd_tumor_pipeline.stages.spectrum import EmpiricalPSDComputer
from psd_tumor_pipeline.stages.normalization import IntegralP0Estimator
from psd_tumor_pipeline.stages.fitting import OptimistixFitter

def test_protocols():
    assert isinstance(SyntheticGenerator(), Generator)
    assert isinstance(TwoPointCorrelation(), CorrelationComputer)
    assert isinstance(EmpiricalPSDComputer(), SpectrumComputer)
    assert isinstance(IntegralP0Estimator(), Normalizer)
    assert isinstance(OptimistixFitter(P0=1.0), Fitter)
