"""Shared fixtures for PSD tumor pipeline tests."""

import pytest
import jax
import jax.numpy as jnp

from psd_tumor_pipeline.types import (
    GenerationOutput,
    CorrelationOutput,
    SyntheticConfig,
    CorrelationConfig,
    SpectrumConfig,
)

@pytest.fixture
def test_key():
    return jax.random.PRNGKey(0)

@pytest.fixture
def mock_generation_output():
    N = 100
    positions = jnp.zeros((N, 2))
    density = jnp.zeros((10, 10))
    volume = jnp.array(100.0)
    return GenerationOutput(
        cell_positions=positions,
        density_field=density,
        volume=volume,
        metadata={}
    )

@pytest.fixture
def mock_correlation_output():
    r_centers = jnp.array([0.5, 1.5, 2.5])
    c2p = jnp.array([1.0, 0.5, 0.1])
    volume = jnp.array(100.0)
    return CorrelationOutput(
        r_centers=r_centers,
        c2p_smoothed=c2p,
        volume_estimate=volume
    )
