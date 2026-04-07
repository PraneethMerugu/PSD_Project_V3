"""Python Fire CLI for the PSD tumor calibration pipeline."""

import sys

import fire
import jax
import numpy as np

from psd_tumor_pipeline.pipeline import TumorCalibrationPipeline
from psd_tumor_pipeline.stages.averaging import MeanPSDAverage
from psd_tumor_pipeline.stages.correlation import TwoPointCorrelation
from psd_tumor_pipeline.stages.fitting import OptimistixFitter
from psd_tumor_pipeline.stages.generation import SyntheticGenerator
from psd_tumor_pipeline.stages.normalization import IntegralP0Estimator
from psd_tumor_pipeline.stages.spectrum import EmpiricalPSDComputer, analytical_psd
from psd_tumor_pipeline.types import (
    CorrelationConfig,
    OptimizationConfig,
    SpectrumConfig,
    SyntheticConfig,
)


class GenerateCLI:
    """Generate synthetic tumor biopsy data."""

    def synthetic(self, gamma: float = 0.1, D: float = 2.0, t: float = 10.0, seed: int = 42):
        print(f"Generating synthetic data (gamma={gamma}, D={D}, t={t})...")
        key = jax.random.PRNGKey(seed)
        generator = SyntheticGenerator()
        output = generator(key, gamma, D, t)
        print(f"Generated {output.cell_positions.shape[0]} cells.")
        return "Done."


class CorrelateCLI:
    """Compute 2-point correlation function."""

    def compute(self, r_max: float = 100.0, dr: float = 1.0):
        print("Compute correlation (requires positions)...")
        # In a real CLI, we would load positions from disk here
        return "Done."


class SpectrumCLI:
    """Compute power spectral density."""

    def empirical(self):
        print("Compute empirical PSD...")
        return "Done."

    def analytical(self, gamma: float, D: float, P0: float):
        print(f"Compute analytical PSD for gamma={gamma}, D={D}, P0={P0}...")
        return "Done."


class FullPipelineCLI:
    """Run full calibration pipeline."""

    def run(
        self,
        gamma: float = 2.0,
        D: float = 2.0,
        t: float = 1.0,
        seed: int = 42,
        # Generator config
        grid_size: int = 1024,
        resolution: float = 1.0,
        rho_0_rate: float = 7e-3,
        # Correlator config
        r_max: float = 100.0,
        dr: float = 1.0,
        smooth_window: int = 3,
        # Spectrum config
        k_min: float = 0.01,
        k_max: float = 1.0,
        num_k: int = 300,
        # Optimization config
        max_steps: int = 2000,
        tol: float = 1e-6,
        gamma_min: float = 0.5,
        gamma_max: float = 4.0,
        D_min: float = 0.5,
        D_max: float = 4.0,
    ):
        """Run single-ROI pipeline (original behaviour).

        Args:
            gamma: True proliferation rate (for synthetic generation)
            D: True diffusion coefficient (for synthetic generation)
            t: Time parameter (for synthetic generation)
            seed: Random seed
            grid_size: Grid size (will be grid_size x grid_size)
            resolution: Grid resolution
            rho_0_rate: Initial cell seeding rate
            r_max: Maximum radius for correlation computation
            dr: Radial bin size for correlation
            smooth_window: Smoothing window size for correlation
            k_min: Minimum wavenumber for PSD
            k_max: Maximum wavenumber for PSD
            num_k: Number of wavenumber points
            max_steps: Maximum optimization steps
            tol: Optimization tolerance
            gamma_min: Lower bound for gamma parameter search
            gamma_max: Upper bound for gamma parameter search
            D_min: Lower bound for D parameter search
            D_max: Upper bound for D parameter search
        """
        print("Initializing pipeline...")
        pipeline = TumorCalibrationPipeline(
            generator=SyntheticGenerator(
                config=SyntheticConfig(
                    grid_size=(grid_size, grid_size), resolution=resolution, rho_0_rate=rho_0_rate
                )
            ),
            correlator=TwoPointCorrelation(
                config=CorrelationConfig(r_max=r_max, dr=dr, smooth_window=smooth_window)
            ),
            spectrum=EmpiricalPSDComputer(
                config=SpectrumConfig(k_min=k_min, k_max=k_max, num_k=num_k)
            ),
            normalizer=IntegralP0Estimator(),
            fitter=OptimistixFitter(
                P0=1.0,
                config=OptimizationConfig(
                    max_steps=max_steps,
                    tol=tol,
                    gamma_min=gamma_min,
                    gamma_max=gamma_max,
                    D_min=D_min,
                    D_max=D_max,
                ),
            ),
        )

        key = jax.random.PRNGKey(seed)
        print(f"Running single-ROI pipeline (gamma={gamma}, D={D}, t={t})...")
        result = pipeline.run(key, gamma, D, t)

        fit_params = np.array(result.params)
        print(f"\nResults:")
        print(f"  Fitted gamma: {fit_params[0]:.6f} (True: {gamma})")
        print(f"  Fitted D: {fit_params[1]:.6f} (True: {D})")
        print(f"  Loss: {result.loss:.6e}")
        print(f"  Converged: {result.converged}")
        print(f"  P0: {result.P0:.6f}")

        return "Done."

    def multi_roi(
        self,
        gamma: float = 2.0,
        D: float = 2.0,
        t: float = 1.0,
        n_rois: int = 3,
        seed: int = 42,
        # Generator config
        grid_size: int = 1024,
        resolution: float = 0.5,
        rho_0_rate: float = 7e-3,
        # Correlator config
        r_max: float = 100.0,
        dr: float = 1,
        smooth_window: int = 3,
        # Spectrum config
        k_min: float = 0.0001,
        k_max: float = 10.0,
        num_k: int = 500,
        # Optimization config
        max_steps: int = 1000,
        tol: float = 1e-6,
        gamma_min: float = 0.5,
        gamma_max: float = 4.0,
        D_min: float = 0.5,
        D_max: float = 4.0,
    ):
        """Run multi-ROI pipeline (paper Fig. 4 methodology).

        Generates n_rois synthetic ROIs with independent PRNG keys,
        computes the PSD for each, averages them, then fits gamma and D.

        Args:
            gamma: True proliferation rate (for synthetic generation)
            D: True diffusion coefficient (for synthetic generation)
            t: Time parameter (for synthetic generation)
            n_rois: Number of ROIs to generate and average
            seed: Random seed
            grid_size: Grid size (will be grid_size x grid_size)
            resolution: Grid resolution
            rho_0_rate: Initial cell seeding rate (notebook default: 7e-3)
            r_max: Maximum radius for correlation computation
            dr: Radial bin size for correlation (notebook default: 0.001)
            smooth_window: Smoothing window size for correlation
            k_min: Minimum wavenumber for PSD (notebook default: 0.0001)
            k_max: Maximum wavenumber for PSD (notebook default: 1.0)
            num_k: Number of wavenumber points (notebook default: 500)
            max_steps: Maximum optimization steps
            tol: Optimization tolerance
            gamma_min: Lower bound for gamma parameter search
            gamma_max: Upper bound for gamma parameter search
            D_min: Lower bound for D parameter search
            D_max: Upper bound for D parameter search
        """
        print(f"Initializing multi-ROI pipeline (n_rois={n_rois})...")
        pipeline = TumorCalibrationPipeline(
            generator=SyntheticGenerator(
                config=SyntheticConfig(
                    grid_size=(grid_size, grid_size), resolution=resolution, rho_0_rate=rho_0_rate
                )
            ),
            correlator=TwoPointCorrelation(
                config=CorrelationConfig(r_max=r_max, dr=dr, smooth_window=smooth_window)
            ),
            spectrum=EmpiricalPSDComputer(
                config=SpectrumConfig(k_min=k_min, k_max=k_max, num_k=num_k)
            ),
            normalizer=IntegralP0Estimator(),
            fitter=OptimistixFitter(
                P0=1.0,
                config=OptimizationConfig(
                    max_steps=max_steps,
                    tol=tol,
                    gamma_min=gamma_min,
                    gamma_max=gamma_max,
                    D_min=D_min,
                    D_max=D_max,
                ),
            ),
            averager=MeanPSDAverage(),
        )

        # Split one root key into n_rois independent sub-keys
        root_key = jax.random.PRNGKey(seed)
        roi_keys = jax.random.split(root_key, n_rois)

        print(f"Running multi-ROI pipeline (gamma={gamma}, D={D}, t={t}, ROIs={n_rois})...")
        result = pipeline.run_multi_roi(roi_keys, gamma, D, t)

        fit_params = np.array(result.params)
        print(f"\nResults (averaged over {n_rois} ROIs):")
        print(f"  Fitted gamma: {fit_params[0]:.6f} (True: {gamma})")
        print(f"  Fitted D: {fit_params[1]:.6f} (True: {D})")
        print(f"  Loss: {result.loss:.6e}")
        print(f"  Converged: {result.converged}")
        print(f"  P0: {result.P0:.6f}")

        return "Done."


class PipelineCLI:
    """Top-level CLI for tumor calibration pipeline."""

    def __init__(self):
        self.generate = GenerateCLI()
        self.correlate = CorrelateCLI()
        self.spectrum = SpectrumCLI()
        self.pipeline = FullPipelineCLI()


def main():
    fire.Fire(PipelineCLI)


if __name__ == "__main__":
    main()
