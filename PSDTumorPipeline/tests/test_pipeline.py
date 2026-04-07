"""Test pipeline execution."""

import jax
from psd_tumor_pipeline.pipeline import TumorCalibrationPipeline
from psd_tumor_pipeline.stages.generation import SyntheticGenerator
from psd_tumor_pipeline.stages.correlation import TwoPointCorrelation
from psd_tumor_pipeline.stages.spectrum import EmpiricalPSDComputer
from psd_tumor_pipeline.stages.normalization import IntegralP0Estimator
from psd_tumor_pipeline.stages.fitting import OptimistixFitter

def test_pipeline_instantiation():
    pipeline = TumorCalibrationPipeline(
        generator=SyntheticGenerator(),
        correlator=TwoPointCorrelation(),
        spectrum=EmpiricalPSDComputer(),
        normalizer=IntegralP0Estimator(),
        fitter=OptimistixFitter(P0=1.0)
    )
    assert pipeline is not None

def test_pipeline_run(test_key):
    pipeline = TumorCalibrationPipeline(
        generator=SyntheticGenerator(),
        correlator=TwoPointCorrelation(),
        spectrum=EmpiricalPSDComputer(),
        normalizer=IntegralP0Estimator(),
        fitter=OptimistixFitter(P0=1.0)
    )
    result = pipeline.run(test_key, gamma=0.1, D=2.0, t=2.0)
    
    assert result is not None
    assert result.params.shape == (2,)
    # Just checking it runs without error
    assert "backend" in result.metadata
