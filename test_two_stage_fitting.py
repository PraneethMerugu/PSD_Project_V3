#!/usr/bin/env python3
"""Test two-stage parameter fitting for PSD tumor pipeline.

Stage 1: Estimate gamma from low-k regime (k <= k_transition)
Stage 2: Estimate D from full k-range with gamma fixed

This tests whether decoupling the parameters by k-regime improves identifiability.
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import equinox as eqx

sys.path.insert(
    0, "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/PSDTumorPipeline/src"
)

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
)

import optimistix as optx

jax.config.update("jax_enable_x64", True)


def generate_synthetic_data(
    gamma_true: float, D_true: float, t: float = 1.0, seed: int = 42
):
    """Generate synthetic multi-ROI data."""
    pipeline = TumorCalibrationPipeline(
        generator=SyntheticGenerator(
            config=SyntheticConfig(
                grid_size=(512, 512), resolution=1.0, rho_0_rate=7e-3
            )
        ),
        correlator=TwoPointCorrelation(
            config=CorrelationConfig(r_max=100.0, dr=1.0, smooth_window=3)
        ),
        spectrum=EmpiricalPSDComputer(
            config=SpectrumConfig(k_min=0.0001, k_max=0.85, num_k=500)
        ),
        normalizer=IntegralP0Estimator(),
        fitter=OptimistixFitter(P0=1.0),
        averager=MeanPSDAverage(),
    )

    root_key = jax.random.PRNGKey(seed)
    roi_keys = jax.random.split(root_key, 3)

    psd_list = []
    for key in roi_keys:
        gen_out = pipeline.generator(key, gamma_true, D_true, t)
        corr_out = pipeline.correlator(gen_out.cell_positions)
        spec_out = pipeline.spectrum(corr_out, gen_out.cell_positions)
        psd_list.append(spec_out.empirical_psd)

    avg_psd = pipeline.averager(jnp.stack(psd_list, axis=0))
    k_values = spec_out.k_values
    P0 = pipeline.normalizer(k_values, avg_psd)

    return k_values, avg_psd, P0


def fit_gamma_from_low_k(
    k_values: jnp.ndarray,
    empirical_psd: jnp.ndarray,
    P0: float,
    k_transition: float = 0.3,
    gamma_bounds: Tuple[float, float] = (0.5, 4.0),
) -> Tuple[float, float]:
    """Stage 1: Fit gamma using only low-k data where D effect is minimal.

    At low k: P(k) ≈ P0² · exp(2γt) · sinc²(0) ≈ P0² · exp(2γt)
    We minimize the residual over k < k_transition.
    """
    # Select low-k regime
    low_k_mask = k_values <= k_transition
    k_low = k_values[low_k_mask]
    psd_low = empirical_psd[low_k_mask]

    if len(k_low) < 5:
        # Fallback if too few points
        k_transition = float(k_values[len(k_values) // 10])  # Use first 10%
        low_k_mask = k_values <= k_transition
        k_low = k_values[low_k_mask]
        psd_low = empirical_psd[low_k_mask]

    log_emp_low = jnp.log(jnp.maximum(psd_low, 1e-10))
    gamma_min, gamma_max = gamma_bounds

    # Initial guess
    gamma_init = (gamma_min + gamma_max) / 2.0
    y0 = jnp.array([_encode(gamma_init, gamma_min, gamma_max)])

    def residual_fn(encoded_gamma):
        gamma = _decode(encoded_gamma[0], gamma_min, gamma_max)
        # Model: log P = 2*log(P0) + log[(exp((gamma - k²D)*t) - 1)/((gamma - k²D)*t)]²
        # At low k, k²D is small, so we approximate
        u = (gamma - (k_low**2) * 0.5) * 1.0  # Assume D≈0.5 for approximation
        eps = 1e-7
        safe_u = jnp.where(jnp.abs(u) < eps, 1.0, u)
        ratio = jnp.where(
            jnp.abs(u) < eps, 1.0 + safe_u / 2.0, jnp.expm1(safe_u) / safe_u
        )
        log_model = 2 * jnp.log(P0) + 2 * jnp.log(jnp.maximum(ratio, 1e-10))
        return log_emp_low - log_model

    solver = optx.LevenbergMarquardt(rtol=1e-6, atol=1e-6)

    try:
        result = optx.least_squares(
            fn=residual_fn, solver=solver, y0=y0, max_steps=500, throw=False
        )

        fitted_gamma = float(_decode(result.value[0], gamma_min, gamma_max))
        final_loss = float(jnp.mean(residual_fn(result.value) ** 2))

        return fitted_gamma, final_loss
    except Exception as e:
        return gamma_init, float("inf")


def fit_D_with_fixed_gamma(
    k_values: jnp.ndarray,
    empirical_psd: jnp.ndarray,
    P0: float,
    gamma_fixed: float,
    D_bounds: Tuple[float, float] = (0.5, 4.0),
) -> Tuple[float, float]:
    """Stage 2: Fit D using full k-range with gamma fixed.

    With gamma fixed, we optimize D to match the high-k roll-off.
    """
    log_emp = jnp.log(jnp.maximum(empirical_psd, 1e-10))
    D_min, D_max = D_bounds

    # Initial guess
    D_init = (D_min + D_max) / 2.0
    y0 = jnp.array([_encode(D_init, D_min, D_max)])

    def residual_fn(encoded_D):
        D = _decode(encoded_D[0], D_min, D_max)
        ana_psd = analytical_psd(k=k_values, gamma=gamma_fixed, D=D, P0=P0)
        log_ana = jnp.log(jnp.maximum(ana_psd, 1e-10))
        return log_emp - log_ana

    solver = optx.LevenbergMarquardt(rtol=1e-6, atol=1e-6)

    try:
        result = optx.least_squares(
            fn=residual_fn, solver=solver, y0=y0, max_steps=500, throw=False
        )

        fitted_D = float(_decode(result.value[0], D_min, D_max))
        final_loss = float(jnp.mean(residual_fn(result.value) ** 2))

        return fitted_D, final_loss
    except Exception as e:
        return D_init, float("inf")


def two_stage_fit(
    k_values: jnp.ndarray,
    empirical_psd: jnp.ndarray,
    P0: float,
    k_transition: float = 0.3,
) -> Tuple[float, float, float]:
    """Perform two-stage fitting.

    Returns:
        (fitted_gamma, fitted_D, total_loss)
    """
    # Stage 1: Fit gamma from low-k
    gamma_fit, gamma_loss = fit_gamma_from_low_k(
        k_values, empirical_psd, P0, k_transition
    )

    # Stage 2: Fit D with gamma fixed
    D_fit, D_loss = fit_D_with_fixed_gamma(k_values, empirical_psd, P0, gamma_fit)

    # Total loss
    total_loss = gamma_loss + D_loss

    return gamma_fit, D_fit, total_loss


def single_stage_fit(
    k_values: jnp.ndarray, empirical_psd: jnp.ndarray, P0: float
) -> Tuple[float, float, float]:
    """Standard single-stage fitting for comparison."""
    fitter = OptimistixFitter(
        P0=P0, config=OptimizationConfig(max_steps=1000, tol=1e-6)
    )
    result = fitter.fit(empirical_psd, k_values)

    return float(result.params[0]), float(result.params[1]), float(result.loss)


def test_single_case(gamma_true: float, D_true: float, k_transition: float = 0.3):
    """Test both fitting methods on a single parameter set."""
    print(f"\nTesting γ={gamma_true}, D={D_true} (k_transition={k_transition})")

    # Generate data
    k_values, empirical_psd, P0 = generate_synthetic_data(gamma_true, D_true)

    # Single-stage fit
    print("  Single-stage fitting...")
    ss_gamma, ss_D, ss_loss = single_stage_fit(k_values, empirical_psd, P0)

    # Two-stage fit
    print("  Two-stage fitting...")
    ts_gamma, ts_D, ts_loss = two_stage_fit(k_values, empirical_psd, P0, k_transition)

    # Calculate errors
    results = {
        "true": {"gamma": gamma_true, "D": D_true},
        "single_stage": {
            "gamma": ss_gamma,
            "D": ss_D,
            "loss": ss_loss,
            "gamma_error": abs(ss_gamma - gamma_true),
            "D_error": abs(ss_D - D_true),
            "gamma_error_pct": abs(ss_gamma - gamma_true) / gamma_true * 100,
            "D_error_pct": abs(ss_D - D_true) / D_true * 100 if D_true > 0 else 0,
        },
        "two_stage": {
            "gamma": ts_gamma,
            "D": ts_D,
            "loss": ts_loss,
            "gamma_error": abs(ts_gamma - gamma_true),
            "D_error": abs(ts_D - D_true),
            "gamma_error_pct": abs(ts_gamma - gamma_true) / gamma_true * 100,
            "D_error_pct": abs(ts_D - D_true) / D_true * 100 if D_true > 0 else 0,
        },
    }

    # Print comparison
    print(f"  True:      γ={gamma_true:.3f}, D={D_true:.3f}")
    print(
        f"  Single:    γ={ss_gamma:.3f} (error={results['single_stage']['gamma_error_pct']:.1f}%), "
        f"D={ss_D:.3f} (error={results['single_stage']['D_error_pct']:.1f}%)"
    )
    print(
        f"  Two-stage: γ={ts_gamma:.3f} (error={results['two_stage']['gamma_error_pct']:.1f}%), "
        f"D={ts_D:.3f} (error={results['two_stage']['D_error_pct']:.1f}%)"
    )

    # Determine winner
    ss_total_error = (
        results["single_stage"]["gamma_error_pct"]
        + results["single_stage"]["D_error_pct"]
    )
    ts_total_error = (
        results["two_stage"]["gamma_error_pct"] + results["two_stage"]["D_error_pct"]
    )

    if ts_total_error < ss_total_error:
        improvement = (ss_total_error - ts_total_error) / ss_total_error * 100
        print(f"  ✓ Two-stage wins (improvement: {improvement:.1f}%)")
        results["winner"] = "two_stage"
    else:
        print(f"  ✗ Single-stage wins or tie")
        results["winner"] = "single_stage"

    return results


def create_comparison_plot(all_results, output_path):
    """Create comprehensive comparison visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Extract data
    true_gamma = [r["true"]["gamma"] for r in all_results]
    true_D = [r["true"]["D"] for r in all_results]

    ss_gamma = [r["single_stage"]["gamma"] for r in all_results]
    ss_D = [r["single_stage"]["D"] for r in all_results]
    ss_gamma_err = [r["single_stage"]["gamma_error_pct"] for r in all_results]
    ss_D_err = [r["single_stage"]["D_error_pct"] for r in all_results]

    ts_gamma = [r["two_stage"]["gamma"] for r in all_results]
    ts_D = [r["two_stage"]["D"] for r in all_results]
    ts_gamma_err = [r["two_stage"]["gamma_error_pct"] for r in all_results]
    ts_D_err = [r["two_stage"]["D_error_pct"] for r in all_results]

    # Plot 1: Gamma recovery scatter
    ax = axes[0, 0]
    ax.scatter(
        true_gamma,
        ss_gamma,
        c="blue",
        marker="o",
        s=100,
        alpha=0.6,
        label="Single-stage",
    )
    ax.scatter(
        true_gamma, ts_gamma, c="red", marker="s", s=100, alpha=0.6, label="Two-stage"
    )
    ax.plot([0.5, 3.5], [0.5, 3.5], "k--", alpha=0.5, label="Perfect fit")
    ax.set_xlabel("True γ")
    ax.set_ylabel("Fitted γ")
    ax.set_title("Gamma Recovery Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0.5, 3.5)

    # Plot 2: D recovery scatter
    ax = axes[0, 1]
    ax.scatter(
        true_D, ss_D, c="blue", marker="o", s=100, alpha=0.6, label="Single-stage"
    )
    ax.scatter(true_D, ts_D, c="red", marker="s", s=100, alpha=0.6, label="Two-stage")
    ax.plot([0.5, 3.5], [0.5, 3.5], "k--", alpha=0.5, label="Perfect fit")
    ax.set_xlabel("True D")
    ax.set_ylabel("Fitted D")
    ax.set_title("D Recovery Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0.5, 3.5)

    # Plot 3: Gamma error bar chart
    ax = axes[0, 2]
    x = np.arange(len(all_results))
    width = 0.35
    ax.bar(x - width / 2, ss_gamma_err, width, label="Single-stage", alpha=0.7)
    ax.bar(x + width / 2, ts_gamma_err, width, label="Two-stage", alpha=0.7)
    ax.set_xlabel("Test case")
    ax.set_ylabel("γ error (%)")
    ax.set_title("Gamma Error Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"γ={r['true']['gamma']:.0f}\nD={r['true']['D']:.0f}" for r in all_results],
        fontsize=8,
    )
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 4: D error bar chart
    ax = axes[1, 0]
    ax.bar(x - width / 2, ss_D_err, width, label="Single-stage", alpha=0.7)
    ax.bar(x + width / 2, ts_D_err, width, label="Two-stage", alpha=0.7)
    ax.set_xlabel("Test case")
    ax.set_ylabel("D error (%)")
    ax.set_title("D Error Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"γ={r['true']['gamma']:.0f}\nD={r['true']['D']:.0f}" for r in all_results],
        fontsize=8,
    )
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 5: Total error
    ax = axes[1, 1]
    ss_total = [ss_gamma_err[i] + ss_D_err[i] for i in range(len(all_results))]
    ts_total = [ts_gamma_err[i] + ts_D_err[i] for i in range(len(all_results))]
    ax.bar(x - width / 2, ss_total, width, label="Single-stage", alpha=0.7)
    ax.bar(x + width / 2, ts_total, width, label="Two-stage", alpha=0.7)
    ax.set_xlabel("Test case")
    ax.set_ylabel("Total error (γ% + D%)")
    ax.set_title("Total Error Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"γ={r['true']['gamma']:.0f}\nD={r['true']['D']:.0f}" for r in all_results],
        fontsize=8,
    )
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 6: Win count
    ax = axes[1, 2]
    ss_wins = sum(1 for r in all_results if r["winner"] == "single_stage")
    ts_wins = sum(1 for r in all_results if r["winner"] == "two_stage")
    ax.bar(
        ["Single-stage", "Two-stage"],
        [ss_wins, ts_wins],
        color=["blue", "red"],
        alpha=0.7,
    )
    ax.set_ylabel("Number of wins")
    ax.set_title("Method Comparison (Lower total error = win)")
    ax.grid(True, alpha=0.3, axis="y")

    # Add text with stats
    for i, (ss, ts) in enumerate(zip([ss_wins, ts_wins], [ts_wins, ss_wins])):
        ax.text(
            i,
            ss + 0.1,
            str(ss),
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nComparison plot saved to: {output_path}")
    plt.close()


def main():
    """Run two-stage fitting tests."""
    print("=" * 80)
    print("TWO-STAGE PARAMETER FITTING TEST")
    print("=" * 80)
    print(f"Stage 1: Fit γ from low-k regime (k <= 0.3)")
    print(f"Stage 2: Fit D from full k-range with γ fixed")
    print("=" * 80)

    # Test cases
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
        result = test_single_case(gamma_true, D_true, k_transition=0.3)
        all_results.append(result)

    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    ss_gamma_errors = [r["single_stage"]["gamma_error_pct"] for r in all_results]
    ss_D_errors = [r["single_stage"]["D_error_pct"] for r in all_results]
    ts_gamma_errors = [r["two_stage"]["gamma_error_pct"] for r in all_results]
    ts_D_errors = [r["two_stage"]["D_error_pct"] for r in all_results]

    print(f"\nSingle-stage fitting:")
    print(
        f"  Mean γ error: {np.mean(ss_gamma_errors):.1f}% ± {np.std(ss_gamma_errors):.1f}%"
    )
    print(f"  Mean D error: {np.mean(ss_D_errors):.1f}% ± {np.std(ss_D_errors):.1f}%")
    print(f"  Mean total error: {np.mean(ss_gamma_errors) + np.mean(ss_D_errors):.1f}%")

    print(f"\nTwo-stage fitting:")
    print(
        f"  Mean γ error: {np.mean(ts_gamma_errors):.1f}% ± {np.std(ts_gamma_errors):.1f}%"
    )
    print(f"  Mean D error: {np.mean(ts_D_errors):.1f}% ± {np.std(ts_D_errors):.1f}%")
    print(f"  Mean total error: {np.mean(ts_gamma_errors) + np.mean(ts_D_errors):.1f}%")

    # Win counts
    ss_wins = sum(1 for r in all_results if r["winner"] == "single_stage")
    ts_wins = sum(1 for r in all_results if r["winner"] == "two_stage")
    print(f"\nWin count:")
    print(f"  Single-stage: {ss_wins}/{len(all_results)}")
    print(f"  Two-stage: {ts_wins}/{len(all_results)}")

    # Save results
    output_dir = Path(
        "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/two_stage_results"
    )
    output_dir.mkdir(exist_ok=True)

    results_file = (
        output_dir
        / f"two_stage_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    # Create comparison plot
    plot_file = output_dir / "two_stage_comparison.png"
    create_comparison_plot(all_results, plot_file)

    print("\n" + "=" * 80)
    if ts_wins > ss_wins:
        print("✓ CONCLUSION: Two-stage fitting performs better!")
    elif ss_wins > ts_wins:
        print("✗ CONCLUSION: Single-stage fitting still better")
    else:
        print("= CONCLUSION: Methods are comparable")
    print("=" * 80)


if __name__ == "__main__":
    main()
