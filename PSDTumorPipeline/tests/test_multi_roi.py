"""Tests for multi-ROI averaging pipeline."""

import jax
import jax.numpy as jnp
import pytest

from psd_tumor_pipeline.pipeline import TumorCalibrationPipeline
from psd_tumor_pipeline.stages.generation import SyntheticGenerator
from psd_tumor_pipeline.stages.correlation import TwoPointCorrelation
from psd_tumor_pipeline.stages.spectrum import EmpiricalPSDComputer
from psd_tumor_pipeline.stages.normalization import IntegralP0Estimator
from psd_tumor_pipeline.stages.fitting import OptimistixFitter
from psd_tumor_pipeline.stages.averaging import MeanPSDAverage
from psd_tumor_pipeline.protocols import PSDAverage


def _make_multi_roi_pipeline():
    return TumorCalibrationPipeline(
        generator=SyntheticGenerator(),
        correlator=TwoPointCorrelation(),
        spectrum=EmpiricalPSDComputer(),
        normalizer=IntegralP0Estimator(),
        fitter=OptimistixFitter(P0=1.0),
        averager=MeanPSDAverage(),
    )


# ---------------------------------------------------------------------------
# Unit: MeanPSDAverage
# ---------------------------------------------------------------------------

class TestMeanPSDAverage:
    def test_mean_reduces_roi_axis(self):
        """Shape [n_roi, k] -> [k] by taking mean over ROIs."""
        averager = MeanPSDAverage()
        psd_stack = jnp.ones((3, 50))  # 3 ROIs, 50 wavenumbers
        result = averager(psd_stack)
        assert result.shape == (50,)

    def test_mean_is_correct(self):
        """Verify actual mean values for a hand-crafted stack."""
        averager = MeanPSDAverage()
        psd_stack = jnp.array([[1.0, 2.0, 3.0],
                                [3.0, 4.0, 5.0],
                                [2.0, 6.0, 1.0]])   # shape (3, 3)
        result = averager(psd_stack)
        expected = jnp.array([2.0, 4.0, 3.0])
        assert jnp.allclose(result, expected)

    def test_single_roi_passthrough(self):
        """With 1 ROI the mean is just the original PSD."""
        averager = MeanPSDAverage()
        psd = jnp.array([[1.0, 0.5, 0.2]])  # shape (1, 3)
        result = averager(psd)
        assert jnp.allclose(result, psd[0])


# ---------------------------------------------------------------------------
# Unit: Protocol compliance
# ---------------------------------------------------------------------------

class TestAveragingProtocol:
    def test_mean_psd_average_satisfies_protocol(self):
        assert isinstance(MeanPSDAverage(), PSDAverage)


# ---------------------------------------------------------------------------
# Integration: pipeline.run_multi_roi
# ---------------------------------------------------------------------------

class TestMultiROIPipeline:
    def test_multi_roi_pipeline_instantiation(self):
        pipeline = _make_multi_roi_pipeline()
        assert pipeline.averager is not None

    def test_run_multi_roi_returns_fit_result(self):
        pipeline = _make_multi_roi_pipeline()
        root_key = jax.random.PRNGKey(0)
        roi_keys = jax.random.split(root_key, 3)

        result = pipeline.run_multi_roi(roi_keys, gamma=0.1, D=2.0, t=2.0)

        assert result is not None
        assert result.params.shape == (2,)
        assert "backend" in result.metadata

    def test_run_multi_roi_with_one_roi(self):
        """Degenerate single-ROI case should work identically to run()."""
        pipeline = _make_multi_roi_pipeline()
        key = jax.random.PRNGKey(7)
        keys = [key]

        result = pipeline.run_multi_roi(keys, gamma=0.1, D=2.0, t=2.0)
        assert result.params.shape == (2,)

    def test_run_multi_roi_various_n_rois(self):
        """Smoke-test with 2, 3, and 5 ROIs — all should return valid params."""
        pipeline = _make_multi_roi_pipeline()
        root_key = jax.random.PRNGKey(99)

        for n in (2, 3, 5):
            keys = jax.random.split(root_key, n)
            result = pipeline.run_multi_roi(keys, gamma=0.1, D=2.0, t=2.0)
            assert result.params.shape == (2,), f"Failed for n_rois={n}"

    def test_run_multi_roi_without_averager_raises(self):
        """Pipeline without averager should raise a clear error."""
        pipeline = TumorCalibrationPipeline(
            generator=SyntheticGenerator(),
            correlator=TwoPointCorrelation(),
            spectrum=EmpiricalPSDComputer(),
            normalizer=IntegralP0Estimator(),
            fitter=OptimistixFitter(P0=1.0),
            # averager=None  (default)
        )
        root_key = jax.random.PRNGKey(0)
        keys = jax.random.split(root_key, 3)

        with pytest.raises(ValueError, match="run_multi_roi\\(\\) requires an averager"):
            pipeline.run_multi_roi(keys, gamma=0.1, D=2.0, t=2.0)

    def test_single_roi_run_still_works(self):
        """Original single-ROI run() should be unaffected."""
        pipeline = _make_multi_roi_pipeline()
        key = jax.random.PRNGKey(42)
        result = pipeline.run(key, gamma=0.1, D=2.0, t=2.0)
        assert result.params.shape == (2,)
