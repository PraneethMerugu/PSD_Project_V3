"""Thin orchestrator for the PSD tumor calibration pipeline."""

import jax.numpy as jnp
import equinox as eqx
from jaxtyping import PRNGKeyArray

from psd_tumor_pipeline.protocols import (
    Generator,
    CorrelationComputer,
    SpectrumComputer,
    Normalizer,
    Fitter,
    PSDAverage,
)
from psd_tumor_pipeline.types import typechecker, FitResult, CellPositions


class TumorCalibrationPipeline(eqx.Module):
    """Orchestrates the stages of the PSD parameter estimation pipeline."""

    generator: Generator
    correlator: CorrelationComputer
    spectrum: SpectrumComputer
    normalizer: Normalizer
    fitter: Fitter
    averager: PSDAverage | None = None

    @typechecker
    def run(self, key: PRNGKeyArray, gamma: float, D: float, t: float) -> FitResult:
        """Execute the single-ROI pipeline (backward compatible)."""
        gen_out = self.generator(key, gamma, D, t)
        corr_out = self.correlator(gen_out.cell_positions)
        spec_out = self.spectrum(corr_out, gen_out.cell_positions)

        if self.normalizer is not None:
            P0 = self.normalizer(spec_out.k_values, spec_out.empirical_psd)
        else:
            P0 = None

        # Skip P0 injection for JointFitter (handles P0 internally)
        fitter_with_p0 = self.fitter
        if P0 is not None and hasattr(self.fitter, "P0") and self.fitter.P0 is not None:
            try:
                fitter_with_p0 = eqx.tree_at(lambda f: f.P0, self.fitter, P0)
            except (ValueError, TypeError):
                pass

        fit_result = fitter_with_p0.fit(spec_out.empirical_psd, spec_out.k_values)
        return fit_result

    def run_multi_roi(
        self,
        keys,  # sequence of PRNGKeyArrays, one per ROI
        gamma: float,
        D: float,
        t: float,
    ) -> FitResult:
        """Execute the multi-ROI pipeline matching the paper's Fig. 4 methodology.

        For each ROI key:
          1. Generate cell positions
          2. Compute 2pCF
          3. Compute empirical PSD
        Then average all per-ROI PSDs and fit the R-D equation to the mean.

        Args:
            keys: Sequence of PRNG keys, one per ROI (typically 3, matching paper).
            gamma: Proliferation rate (used for synthetic generation only).
            D: Diffusion coefficient (used for synthetic generation only).
            t: Time parameter (used for synthetic generation only).

        Returns:
            FitResult from fitting the R-D equation to the averaged PSD.
        """
        if self.averager is None:
            raise ValueError(
                "run_multi_roi() requires an averager. "
                "Pass averager=MeanPSDAverage() when constructing the pipeline."
            )

        psd_list = []
        k_values = None

        for key in keys:
            gen_out = self.generator(key, gamma, D, t)
            corr_out = self.correlator(gen_out.cell_positions)
            spec_out = self.spectrum(corr_out, gen_out.cell_positions)
            psd_list.append(spec_out.empirical_psd)
            k_values = spec_out.k_values  # identical grid across ROIs

        # Stack into [n_roi, k] and average
        psd_stack = jnp.stack(psd_list, axis=0)
        avg_psd = self.averager(psd_stack)

        if self.normalizer is not None:
            P0 = self.normalizer(k_values, avg_psd)
        else:
            P0 = None

        # Skip P0 injection for JointFitter (handles P0 internally)
        fitter_with_p0 = self.fitter
        if P0 is not None and hasattr(self.fitter, "P0") and self.fitter.P0 is not None:
            try:
                fitter_with_p0 = eqx.tree_at(lambda f: f.P0, self.fitter, P0)
            except (ValueError, TypeError):
                pass

        return fitter_with_p0.fit(avg_psd, k_values)


class RealDataPipeline(eqx.Module):
    """Orchestrates the pipeline for real tumor data, bypassing synthetic generation."""

    correlator: CorrelationComputer
    spectrum: SpectrumComputer
    normalizer: Normalizer
    fitter: Fitter
    averager: PSDAverage | None = None

    @typechecker
    def run(self, positions: CellPositions) -> FitResult:
        """Execute the single-ROI pipeline for real cell positions."""
        corr_out = self.correlator(positions)
        spec_out = self.spectrum(corr_out, positions)

        P0 = self.normalizer(spec_out.k_values, spec_out.empirical_psd)

        # Skip P0 injection for JointFitter (handles P0 internally)
        fitter_with_p0 = self.fitter
        if hasattr(self.fitter, "P0") and self.fitter.P0 is not None:
            try:
                fitter_with_p0 = eqx.tree_at(lambda f: f.P0, self.fitter, P0)
            except (ValueError, TypeError):
                pass

        return fitter_with_p0.fit(spec_out.empirical_psd, spec_out.k_values)

    def run_multi_roi(
        self,
        positions_list: list[CellPositions],
    ) -> FitResult:
        """Execute the multi-ROI pipeline for real data.

        Args:
            positions_list: A list of cell position arrays, one per ROI.

        Returns:
            FitResult from fitting the R-D equation to the averaged PSD.
        """
        if self.averager is None:
            raise ValueError(
                "run_multi_roi() requires an averager. "
                "Pass averager=MeanPSDAverage() when constructing the pipeline."
            )

        psd_list = []
        k_values = None

        for positions in positions_list:
            corr_out = self.correlator(positions)
            spec_out = self.spectrum(corr_out, positions)
            psd_list.append(spec_out.empirical_psd)
            k_values = spec_out.k_values  # identical grid across ROIs

        # Stack into [n_roi, k] and average
        psd_stack = jnp.stack(psd_list, axis=0)
        avg_psd = self.averager(psd_stack)

        P0 = self.normalizer(k_values, avg_psd)
        fitter_with_p0 = eqx.tree_at(lambda f: f.P0, self.fitter, P0)
        return fitter_with_p0.fit(avg_psd, k_values)
