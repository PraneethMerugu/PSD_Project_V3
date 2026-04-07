#!/usr/bin/env python3
"""Profile likelihood analysis for PSD tumor pipeline parameter estimation.

This script performs profile likelihood analysis to:
1. Profile gamma: fix gamma, optimize D (and optionally P0)
2. Profile D: fix D, optimize gamma (and optionally P0)
3. Compute likelihood ratio statistics and confidence intervals
4. Generate diagnostic visualizations
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Callable, Tuple
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import equinox as eqx

sys.path.insert(0, "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/PSDTumorPipeline/src")

from psd_tumor_pipeline.pipeline import TumorCalibrationPipeline
from psd_tumor_pipeline.stages.generation import SyntheticGenerator
from psd_tumor_pipeline.stages.correlation import TwoPointCorrelation
from psd_tumor_pipeline.stages.spectrum import EmpiricalPSDComputer, analytical_psd
from psd_tumor_pipeline.stages.normalization import IntegralP0Estimator
from psd_tumor_pipeline.stages.fitting import OptimistixFitter, _decode, _encode
from psd_tumor_pipeline.stages.averaging import MeanPSDAverage
from psd_tumor_pipeline.types import (
    SyntheticConfig,
    CorrelationConfig,
    SpectrumConfig,
    OptimizationConfig,
    PSDValues,
    WaveNumbers,
    FloatScalar,
)

import optimistix as optx

jax.config.update("jax_enable_x64", True)


class ProfileLikelihoodAnalyzer:
    """Performs profile likelihood analysis for gamma and D parameters."""

    def __init__(
        self,
        k_values: WaveNumbers,
        empirical_psd: PSDValues,
        P0: FloatScalar,
        gamma_bounds: Tuple[float, float] = (0.5, 4.0),
        D_bounds: Tuple[float, float] = (0.5, 4.0),
        config: OptimizationConfig = None,
    ):
        self.k_values = k_values
        self.empirical_psd = empirical_psd
        self.P0_fixed = P0
        self.gamma_min, self.gamma_max = gamma_bounds
        self.D_min, self.D_max = D_bounds
        self.config = config or OptimizationConfig()

        # Precompute log empirical for residuals
        self.log_emp = jnp.log(jnp.maximum(empirical_psd, 1e-10))

        # Store best fit for reference
        self.best_gamma = None
        self.best_D = None
        self.best_loss = None

    def compute_residual_loss(self, gamma: float, D: float) -> float:
        """Compute sum of squared log-residuals (proportional to -2 log L)."""
        ana_psd = analytical_psd(k=self.k_values, gamma=gamma, D=D, P0=self.P0_fixed)
        log_ana = jnp.log(jnp.maximum(ana_psd, 1e-10))
        residuals = self.log_emp - log_ana
        return float(jnp.sum(residuals**2))

    def fit_with_fixed_gamma(self, gamma_fixed: float) -> Tuple[float, float, bool]:
        """Fit D with gamma fixed, return (fitted_D, loss, converged)."""
        # Encode D bounds
        D_init = (self.D_min + self.D_max) / 2.0
        y0 = jnp.array([_encode(D_init, self.D_min, self.D_max)])

        def residual_fn_D(encoded_D):
            D = _decode(encoded_D[0], self.D_min, self.D_max)
            ana_psd = analytical_psd(k=self.k_values, gamma=gamma_fixed, D=D, P0=self.P0_fixed)
            log_ana = jnp.log(jnp.maximum(ana_psd, 1e-10))
            return self.log_emp - log_ana

        solver = optx.LevenbergMarquardt(rtol=1e-6, atol=1e-6)

        try:
            result = optx.least_squares(
                fn=residual_fn_D, solver=solver, y0=y0, max_steps=500, throw=False
            )

            fitted_D = float(_decode(result.value[0], self.D_min, self.D_max))
            final_loss = float(jnp.mean(residual_fn_D(result.value) ** 2))
            converged = result.result == optx.RESULTS.successful

            return fitted_D, final_loss, converged
        except Exception as e:
            return D_init, float("inf"), False

    def fit_with_fixed_D(self, D_fixed: float) -> Tuple[float, float, bool]:
        """Fit gamma with D fixed, return (fitted_gamma, loss, converged)."""
        # Encode gamma bounds
        gamma_init = (self.gamma_min + self.gamma_max) / 2.0
        y0 = jnp.array([_encode(gamma_init, self.gamma_min, self.gamma_max)])

        def residual_fn_gamma(encoded_gamma):
            gamma = _decode(encoded_gamma[0], self.gamma_min, self.gamma_max)
            ana_psd = analytical_psd(k=self.k_values, gamma=gamma, D=D_fixed, P0=self.P0_fixed)
            log_ana = jnp.log(jnp.maximum(ana_psd, 1e-10))
            return self.log_emp - log_ana

        solver = optx.LevenbergMarquardt(rtol=1e-6, atol=1e-6)

        try:
            result = optx.least_squares(
                fn=residual_fn_gamma, solver=solver, y0=y0, max_steps=500, throw=False
            )

            fitted_gamma = float(_decode(result.value[0], self.gamma_min, self.gamma_max))
            final_loss = float(jnp.mean(residual_fn_gamma(result.value) ** 2))
            converged = result.result == optx.RESULTS.successful

            return fitted_gamma, final_loss, converged
        except Exception as e:
            return gamma_init, float("inf"), False

    def find_global_minimum(self) -> Tuple[float, float, float]:
        """Find global minimum by optimizing both parameters."""
        print("Finding global minimum...")
        fitter = OptimistixFitter(P0=self.P0_fixed, config=self.config)
        result = fitter.fit(self.empirical_psd, self.k_values)

        self.best_gamma = float(result.params[0])
        self.best_D = float(result.params[1])
        self.best_loss = float(result.loss)

        print(
            f"  Best fit: γ={self.best_gamma:.4f}, D={self.best_D:.4f}, loss={self.best_loss:.6e}"
        )
        return self.best_gamma, self.best_D, self.best_loss

    def profile_gamma(self, n_points: int = 50, gamma_range: Tuple[float, float] = None) -> dict:
        """Profile likelihood over gamma values."""
        print(f"\nProfiling gamma with {n_points} points...")

        if gamma_range is None:
            # Center around best fit with some padding
            if self.best_gamma is None:
                self.find_global_minimum()
            center = self.best_gamma
            width = min(center - self.gamma_min, self.gamma_max - center, 1.5)
            gamma_values = np.linspace(
                max(self.gamma_min, center - width), min(self.gamma_max, center + width), n_points
            )
        else:
            gamma_values = np.linspace(gamma_range[0], gamma_range[1], n_points)

        results = {
            "gamma_values": [],
            "fitted_D_values": [],
            "profile_loss": [],
            "converged": [],
            "delta_nll": [],
        }

        for gamma in gamma_values:
            fitted_D, loss, converged = self.fit_with_fixed_gamma(gamma)

            results["gamma_values"].append(float(gamma))
            results["fitted_D_values"].append(fitted_D)
            results["profile_loss"].append(loss)
            results["converged"].append(converged)

            # Delta -2 log L (using best_loss as reference)
            delta = 2 * len(self.k_values) * (loss - self.best_loss) if self.best_loss else 0
            results["delta_nll"].append(float(delta))

        return results

    def profile_D(self, n_points: int = 50, D_range: Tuple[float, float] = None) -> dict:
        """Profile likelihood over D values."""
        print(f"\nProfiling D with {n_points} points...")

        if D_range is None:
            if self.best_D is None:
                self.find_global_minimum()
            center = self.best_D
            width = min(center - self.D_min, self.D_max - center, 1.5)
            D_values = np.linspace(
                max(self.D_min, center - width), min(self.D_max, center + width), n_points
            )
        else:
            D_values = np.linspace(D_range[0], D_range[1], n_points)

        results = {
            "D_values": [],
            "fitted_gamma_values": [],
            "profile_loss": [],
            "converged": [],
            "delta_nll": [],
        }

        for D in D_values:
            fitted_gamma, loss, converged = self.fit_with_fixed_D(D)

            results["D_values"].append(float(D))
            results["fitted_gamma_values"].append(fitted_gamma)
            results["profile_loss"].append(loss)
            results["converged"].append(converged)

            delta = 2 * len(self.k_values) * (loss - self.best_loss) if self.best_loss else 0
            results["delta_nll"].append(float(delta))

        return results

    def compute_confidence_intervals(self, profile_results: dict, param_name: str) -> dict:
        """Compute confidence intervals from profile likelihood."""
        if param_name == "gamma":
            param_values = np.array(profile_results["gamma_values"])
        else:
            param_values = np.array(profile_results["D_values"])

        delta_nll = np.array(profile_results["delta_nll"])

        # Chi-square critical values
        # 1 degree of freedom (profiling 1 parameter)
        ci_68 = 1.0  # ~1 sigma
        ci_90 = 2.71  # ~90% CL
        ci_95 = 3.84  # ~95% CL

        # Find where profile crosses thresholds
        within_68 = param_values[delta_nll <= ci_68]
        within_90 = param_values[delta_nll <= ci_90]
        within_95 = param_values[delta_nll <= ci_95]

        intervals = {
            "best_fit": param_values[np.argmin(delta_nll)],
            "ci_68": (float(within_68.min()), float(within_68.max()))
            if len(within_68) > 0
            else (None, None),
            "ci_90": (float(within_90.min()), float(within_90.max()))
            if len(within_90) > 0
            else (None, None),
            "ci_95": (float(within_95.min()), float(within_95.max()))
            if len(within_95) > 0
            else (None, None),
        }

        return intervals


def generate_synthetic_data(gamma_true: float, D_true: float, t: float = 1.0, seed: int = 42):
    """Generate synthetic multi-ROI data."""
    print(f"\nGenerating synthetic data (γ={gamma_true}, D={D_true}, t={t})...")

    pipeline = TumorCalibrationPipeline(
        generator=SyntheticGenerator(
            config=SyntheticConfig(grid_size=(512, 512), resolution=1.0, rho_0_rate=7e-3)
        ),
        correlator=TwoPointCorrelation(
            config=CorrelationConfig(r_max=100.0, dr=1.0, smooth_window=3)
        ),
        spectrum=EmpiricalPSDComputer(config=SpectrumConfig(k_min=0.0001, k_max=0.85, num_k=500)),
        normalizer=IntegralP0Estimator(),
        fitter=OptimistixFitter(P0=1.0),
        averager=MeanPSDAverage(),
    )

    root_key = jax.random.PRNGKey(seed)
    roi_keys = jax.random.split(root_key, 3)

    # Generate and average PSDs
    psd_list = []
    for key in roi_keys:
        gen_out = pipeline.generator(key, gamma_true, D_true, t)
        corr_out = pipeline.correlator(gen_out.cell_positions)
        spec_out = pipeline.spectrum(corr_out, gen_out.cell_positions)
        psd_list.append(spec_out.empirical_psd)

    avg_psd = pipeline.averager(jnp.stack(psd_list, axis=0))
    k_values = spec_out.k_values

    # Estimate P0
    P0 = pipeline.normalizer(k_values, avg_psd)

    print(f"  Generated {len(psd_list)} ROIs, P0={float(P0):.6f}")

    return k_values, avg_psd, P0


def create_profile_plots(
    gamma_profile: dict,
    D_profile: dict,
    gamma_ci: dict,
    D_ci: dict,
    gamma_true: float,
    D_true: float,
    output_dir: Path,
):
    """Create comprehensive profile likelihood visualizations."""

    fig = plt.figure(figsize=(16, 12))

    # Plot 1: Gamma profile
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(gamma_profile["gamma_values"], gamma_profile["delta_nll"], "b-", linewidth=2)
    ax1.axhline(y=1.0, color="g", linestyle="--", alpha=0.5, label="68% CL")
    ax1.axhline(y=3.84, color="r", linestyle="--", alpha=0.5, label="95% CL")
    ax1.axvline(x=gamma_true, color="k", linestyle=":", alpha=0.7, label=f"True γ={gamma_true}")
    ax1.axvline(
        x=gamma_ci["best_fit"],
        color="purple",
        linestyle="-",
        alpha=0.7,
        label=f"Fit γ={gamma_ci['best_fit']:.3f}",
    )
    ax1.fill_between(
        gamma_profile["gamma_values"],
        0,
        gamma_profile["delta_nll"],
        where=np.array(gamma_profile["delta_nll"]) <= 3.84,
        alpha=0.2,
        color="red",
    )
    ax1.set_xlabel("γ (proliferation rate)")
    ax1.set_ylabel("Δ(-2 log L)")
    ax1.set_title("Profile Likelihood: γ")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 10)

    # Plot 2: D profile
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(D_profile["D_values"], D_profile["delta_nll"], "b-", linewidth=2)
    ax2.axhline(y=1.0, color="g", linestyle="--", alpha=0.5, label="68% CL")
    ax2.axhline(y=3.84, color="r", linestyle="--", alpha=0.5, label="95% CL")
    ax2.axvline(x=D_true, color="k", linestyle=":", alpha=0.7, label=f"True D={D_true}")
    ax2.axvline(
        x=D_ci["best_fit"],
        color="purple",
        linestyle="-",
        alpha=0.7,
        label=f"Fit D={D_ci['best_fit']:.3f}",
    )
    ax2.fill_between(
        D_profile["D_values"],
        0,
        D_profile["delta_nll"],
        where=np.array(D_profile["delta_nll"]) <= 3.84,
        alpha=0.2,
        color="red",
    )
    ax2.set_xlabel("D (diffusion coefficient)")
    ax2.set_ylabel("Δ(-2 log L)")
    ax2.set_title("Profile Likelihood: D")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 10)

    # Plot 3: Nuisance parameter trajectory (D as function of gamma)
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(
        gamma_profile["gamma_values"],
        gamma_profile["fitted_D_values"],
        "g-o",
        markersize=3,
        linewidth=1,
    )
    ax3.axhline(y=D_true, color="k", linestyle=":", alpha=0.7)
    ax3.axvline(x=gamma_true, color="k", linestyle=":", alpha=0.7)
    ax3.set_xlabel("γ (fixed)")
    ax3.set_ylabel("Fitted D (optimized)")
    ax3.set_title("Nuisance Parameter Trajectory")
    ax3.grid(True, alpha=0.3)

    # Plot 4: Nuisance parameter trajectory (gamma as function of D)
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(
        D_profile["D_values"], D_profile["fitted_gamma_values"], "r-o", markersize=3, linewidth=1
    )
    ax4.axhline(y=gamma_true, color="k", linestyle=":", alpha=0.7)
    ax4.axvline(x=D_true, color="k", linestyle=":", alpha=0.7)
    ax4.set_xlabel("D (fixed)")
    ax4.set_ylabel("Fitted γ (optimized)")
    ax4.set_title("Nuisance Parameter Trajectory")
    ax4.grid(True, alpha=0.3)

    # Plot 5: 2D contour approximation from profiles
    ax5 = plt.subplot(2, 3, 5)
    # Create approximate 2D likelihood surface
    gamma_grid = np.array(gamma_profile["gamma_values"])
    D_grid = np.array(D_profile["D_values"])

    # Simple bilinear interpolation for visualization
    gamma_idx = np.argmin(np.abs(gamma_grid - gamma_ci["best_fit"]))
    D_idx = np.argmin(np.abs(D_grid - D_ci["best_fit"]))

    # Plot profile intersections
    ax5.plot(
        gamma_profile["gamma_values"],
        gamma_profile["fitted_D_values"],
        "b-",
        alpha=0.5,
        label="γ profile",
    )
    ax5.plot(
        D_profile["fitted_gamma_values"], D_profile["D_values"], "r-", alpha=0.5, label="D profile"
    )
    ax5.scatter([gamma_true], [D_true], color="green", s=100, marker="*", label="True", zorder=5)
    ax5.scatter(
        [gamma_ci["best_fit"]],
        [D_ci["best_fit"]],
        color="purple",
        s=100,
        marker="x",
        label="Best fit",
        zorder=5,
    )
    ax5.set_xlabel("γ")
    ax5.set_ylabel("D")
    ax5.set_title("Profile Trajectories in (γ, D) Space")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # Plot 6: Loss landscape
    ax6 = plt.subplot(2, 3, 6)
    ax6.semilogy(
        gamma_profile["gamma_values"], gamma_profile["profile_loss"], "b-", label="γ profile"
    )
    ax6_twin = ax6.twinx()
    ax6_twin.semilogy(D_profile["D_values"], D_profile["profile_loss"], "r-", label="D profile")
    ax6.set_xlabel("Parameter value")
    ax6.set_ylabel("Loss (γ profile)", color="b")
    ax6_twin.set_ylabel("Loss (D profile)", color="r")
    ax6.set_title("Profile Loss Functions")
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / f"profile_likelihood_gamma{gamma_true}_D{D_true}.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved figure: {output_path}")
    plt.close()

    return output_path


def run_profile_analysis(gamma_true: float, D_true: float, output_dir: Path):
    """Run complete profile likelihood analysis for one parameter set."""
    print(f"\n{'=' * 80}")
    print(f"PROFILE LIKELIHOOD ANALYSIS: γ={gamma_true}, D={D_true}")
    print(f"{'=' * 80}")

    # Generate data
    k_values, empirical_psd, P0 = generate_synthetic_data(gamma_true, D_true)

    # Create analyzer
    analyzer = ProfileLikelihoodAnalyzer(
        k_values=k_values,
        empirical_psd=empirical_psd,
        P0=P0,
        gamma_bounds=(0.5, 4.0),
        D_bounds=(0.5, 4.0),
    )

    # Find global minimum
    best_gamma, best_D, best_loss = analyzer.find_global_minimum()

    # Profile gamma
    gamma_profile = analyzer.profile_gamma(n_points=40)
    gamma_ci = analyzer.compute_confidence_intervals(gamma_profile, "gamma")

    # Profile D
    D_profile = analyzer.profile_D(n_points=40)
    D_ci = analyzer.compute_confidence_intervals(D_profile, "D")

    # Create visualizations
    fig_path = create_profile_plots(
        gamma_profile, D_profile, gamma_ci, D_ci, gamma_true, D_true, output_dir
    )

    # Compile results
    results = {
        "true_params": {"gamma": gamma_true, "D": D_true},
        "best_fit": {"gamma": best_gamma, "D": best_D, "loss": best_loss},
        "gamma_profile": gamma_profile,
        "D_profile": D_profile,
        "gamma_ci": gamma_ci,
        "D_ci": D_ci,
        "figure_path": str(fig_path),
        "identifiability_assessment": {
            "gamma_is_identifiable": gamma_ci["ci_95"][0] is not None
            and gamma_ci["ci_95"][1] is not None,
            "D_is_identifiable": D_ci["ci_95"][0] is not None and D_ci["ci_95"][1] is not None,
            "gamma_in_ci_95": gamma_ci["ci_95"][0] <= gamma_true <= gamma_ci["ci_95"][1]
            if gamma_ci["ci_95"][0]
            else False,
            "D_in_ci_95": D_ci["ci_95"][0] <= D_true <= D_ci["ci_95"][1]
            if D_ci["ci_95"][0]
            else False,
        },
    }

    # Print summary
    print(f"\n{'=' * 80}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 80}")
    print(f"True parameters:     γ={gamma_true:.3f}, D={D_true:.3f}")
    print(f"Best fit:            γ={best_gamma:.3f}, D={best_D:.3f}")
    print(f"\nγ Confidence Intervals:")
    print(
        f"  68%: [{gamma_ci['ci_68'][0]:.3f}, {gamma_ci['ci_68'][1]:.3f}]"
        if gamma_ci["ci_68"][0]
        else "  68%: Not bounded"
    )
    print(
        f"  95%: [{gamma_ci['ci_95'][0]:.3f}, {gamma_ci['ci_95'][1]:.3f}]"
        if gamma_ci["ci_95"][0]
        else "  95%: Not bounded"
    )
    print(f"\nD Confidence Intervals:")
    print(
        f"  68%: [{D_ci['ci_68'][0]:.3f}, {D_ci['ci_68'][1]:.3f}]"
        if D_ci["ci_68"][0]
        else "  68%: Not bounded"
    )
    print(
        f"  95%: [{D_ci['ci_95'][0]:.3f}, {D_ci['ci_95'][1]:.3f}]"
        if D_ci["ci_95"][0]
        else "  95%: Not bounded"
    )
    print(f"\nCoverage check:")
    print(f"  True γ in 95% CI: {results['identifiability_assessment']['gamma_in_ci_95']}")
    print(f"  True D in 95% CI: {results['identifiability_assessment']['D_in_ci_95']}")
    print(f"{'=' * 80}\n")

    return results


def main():
    """Run profile likelihood analysis for multiple parameter sets."""
    output_dir = Path(
        "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/profile_likelihood_results"
    )
    output_dir.mkdir(exist_ok=True)

    # Test cases covering the parameter space
    test_cases = [
        (1.0, 1.0),
        (1.0, 2.0),
        (1.0, 3.0),
        (2.0, 1.0),
        (2.0, 2.0),
        (2.0, 3.0),
        (3.0, 1.0),
        (3.0, 2.0),
        (3.0, 3.0),
    ]

    all_results = []

    for gamma_true, D_true in test_cases:
        try:
            results = run_profile_analysis(gamma_true, D_true, output_dir)
            all_results.append(results)
        except Exception as e:
            print(f"Error processing γ={gamma_true}, D={D_true}: {e}")
            import traceback

            traceback.print_exc()

    # Save all results
    results_file = (
        output_dir / f"profile_likelihood_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(results_file, "w") as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = []
        for r in all_results:
            sr = {
                "true_params": r["true_params"],
                "best_fit": r["best_fit"],
                "gamma_ci": r["gamma_ci"],
                "D_ci": r["D_ci"],
                "identifiability_assessment": r["identifiability_assessment"],
                "figure_path": r["figure_path"],
            }
            serializable_results.append(sr)
        json.dump(serializable_results, f, indent=2)

    print(f"\n\nAll results saved to: {results_file}")
    print(f"Figures saved to: {output_dir}")

    # Create summary report
    create_summary_report(all_results, output_dir)


def create_summary_report(all_results: list, output_dir: Path):
    """Create a text summary report of all analyses."""
    report_path = output_dir / "profile_likelihood_summary.txt"

    with open(report_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("PROFILE LIKELIHOOD ANALYSIS SUMMARY REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        # Overall statistics
        f.write("OVERALL STATISTICS\n")
        f.write("-" * 80 + "\n")

        gamma_in_ci = sum(
            1 for r in all_results if r["identifiability_assessment"]["gamma_in_ci_95"]
        )
        D_in_ci = sum(1 for r in all_results if r["identifiability_assessment"]["D_in_ci_95"])

        f.write(f"Total test cases: {len(all_results)}\n")
        f.write(
            f"γ coverage (true in 95% CI): {gamma_in_ci}/{len(all_results)} ({100 * gamma_in_ci / len(all_results):.1f}%)\n"
        )
        f.write(
            f"D coverage (true in 95% CI): {D_in_ci}/{len(all_results)} ({100 * D_in_ci / len(all_results):.1f}%)\n"
        )
        f.write("\n")

        # Individual results table
        f.write("INDIVIDUAL RESULTS\n")
        f.write("-" * 80 + "\n")
        f.write(
            f"{'True γ':<8} {'True D':<8} {'Fit γ':<8} {'Fit D':<8} {'γ Error':<10} {'D Error':<10} {'γ in CI':<8} {'D in CI':<8}\n"
        )
        f.write("-" * 80 + "\n")

        for r in all_results:
            true_g = r["true_params"]["gamma"]
            true_D = r["true_params"]["D"]
            fit_g = r["best_fit"]["gamma"]
            fit_D = r["best_fit"]["D"]
            g_err = abs(fit_g - true_g) / true_g * 100
            D_err = abs(fit_D - true_D) / true_D * 100 if true_D > 0 else 0
            g_cov = "Yes" if r["identifiability_assessment"]["gamma_in_ci_95"] else "No"
            D_cov = "Yes" if r["identifiability_assessment"]["D_in_ci_95"] else "No"

            f.write(
                f"{true_g:<8.1f} {true_D:<8.1f} {fit_g:<8.3f} {fit_D:<8.3f} {g_err:<10.1f} {D_err:<10.1f} {g_cov:<8} {D_cov:<8}\n"
            )

        f.write("\n" + "=" * 80 + "\n")
        f.write("CONCLUSIONS\n")
        f.write("-" * 80 + "\n")

        if gamma_in_ci / len(all_results) < 0.5:
            f.write("⚠️  GAMMA: Poor coverage - the fitting procedure is systematically biased.\n")
        elif gamma_in_ci / len(all_results) < 0.8:
            f.write("⚡ GAMMA: Moderate coverage - some bias present but partially functional.\n")
        else:
            f.write("✅ GAMMA: Good coverage - procedure is working correctly.\n")

        if D_in_ci / len(all_results) < 0.5:
            f.write("⚠️  D: Poor coverage - the fitting procedure is systematically biased.\n")
        elif D_in_ci / len(all_results) < 0.8:
            f.write("⚡ D: Moderate coverage - some bias present but partially functional.\n")
        else:
            f.write("✅ D: Good coverage - procedure is working correctly.\n")

        f.write("\n" + "=" * 80 + "\n")

    print(f"Summary report saved to: {report_path}")


if __name__ == "__main__":
    main()
