#!/usr/bin/env python3
"""Comprehensive loss landscape analysis across gamma and D parameter space.

Generates loss landscape visualizations for a grid of (gamma, D) values:
- gamma: 1.0 to 3.0 in steps of 0.25 (9 values)
- D: 1.0 to 3.0 in steps of 0.25 (9 values)
- Total: 81 parameter combinations

For each combination, creates:
- Loss landscape plots for multiple P0 values
- Comparison figure showing how minimum moves with P0
- Summary statistics

Organizes output in folders: results/gamma_{gamma}/D_{D}/
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

sys.path.insert(
    0, "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/PSDTumorPipeline/src"
)

from psd_tumor_pipeline.pipeline import TumorCalibrationPipeline
from psd_tumor_pipeline.stages.generation import SyntheticGenerator
from psd_tumor_pipeline.stages.correlation import TwoPointCorrelation
from psd_tumor_pipeline.stages.spectrum import EmpiricalPSDComputer, analytical_psd
from psd_tumor_pipeline.stages.normalization import IntegralP0Estimator
from psd_tumor_pipeline.stages.averaging import MeanPSDAverage
from psd_tumor_pipeline.types import SyntheticConfig, CorrelationConfig, SpectrumConfig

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
        fitter=None,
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
    P0_estimated = pipeline.normalizer(k_values, avg_psd)

    return np.array(k_values), np.array(avg_psd), float(P0_estimated)


def compute_loss_grid(k_values, empirical_psd, P0, gamma_grid, D_grid):
    """Compute loss over a 2D grid of (gamma, D) values."""
    loss_grid = np.zeros((len(gamma_grid), len(D_grid)))
    log_emp = np.log(np.maximum(empirical_psd, 1e-10))

    for i, gamma in enumerate(gamma_grid):
        for j, D in enumerate(D_grid):
            ana_psd = analytical_psd(
                k=jnp.array(k_values), gamma=float(gamma), D=float(D), P0=float(P0)
            )
            log_ana = np.log(np.maximum(np.array(ana_psd), 1e-10))
            loss = np.mean((log_emp - log_ana) ** 2)
            loss_grid[i, j] = loss

    return loss_grid


def find_minimum(loss_grid, gamma_grid, D_grid):
    """Find the minimum in the loss grid."""
    min_idx = np.unravel_index(np.argmin(loss_grid), loss_grid.shape)
    return gamma_grid[min_idx[0]], D_grid[min_idx[1]], loss_grid[min_idx]


def create_landscape_plots(
    k_values,
    empirical_psd,
    gamma_true,
    D_true,
    P0_values,
    output_dir,
    create_individual=True,
):
    """Create landscape plots for different P0 values."""

    gamma_min, gamma_max = 0.5, 4.0
    D_min, D_max = 0.5, 4.0
    n_points = 50

    gamma_grid = np.linspace(gamma_min, gamma_max, n_points)
    D_grid = np.linspace(D_min, D_max, n_points)
    gamma_mesh, D_mesh = np.meshgrid(gamma_grid, D_grid, indexing="ij")

    results = []

    for idx, P0 in enumerate(P0_values):
        loss_grid = compute_loss_grid(k_values, empirical_psd, P0, gamma_grid, D_grid)
        min_gamma, min_D, min_loss = find_minimum(loss_grid, gamma_grid, D_grid)

        gamma_error = abs(min_gamma - gamma_true)
        D_error = abs(min_D - D_true)

        results.append(
            {
                "P0": P0,
                "min_gamma": min_gamma,
                "min_D": min_D,
                "min_loss": min_loss,
                "gamma_error": gamma_error,
                "D_error": D_error,
            }
        )

        if create_individual:
            # Create figure
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))

            log_loss = np.log10(loss_grid + 1e-10)

            # Plot 1: 2D Contour
            ax = axes[0, 0]
            contour = ax.contourf(
                gamma_mesh, D_mesh, log_loss, levels=20, cmap="viridis"
            )
            ax.contour(
                gamma_mesh,
                D_mesh,
                log_loss,
                levels=10,
                colors="white",
                alpha=0.3,
                linewidths=0.5,
            )
            ax.plot(
                gamma_true, D_true, "r*", markersize=20, label="True (γ, D)", zorder=5
            )
            ax.plot(
                min_gamma,
                min_D,
                "gx",
                markersize=15,
                label=f"Min (γ={min_gamma:.2f}, D={min_D:.2f})",
                zorder=5,
            )
            ax.set_xlabel("γ (proliferation rate)")
            ax.set_ylabel("D (diffusion coefficient)")
            ax.set_title(f"Loss Landscape: P0={P0:.6f}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.colorbar(contour, ax=ax, label="log₁₀(Loss)")

            # Plot 2: Cross-section along gamma
            ax = axes[0, 1]
            D_idx = np.argmin(np.abs(D_grid - D_true))
            ax.plot(gamma_grid, loss_grid[:, D_idx], "b-", linewidth=2)
            ax.axvline(
                x=gamma_true, color="red", linestyle="--", alpha=0.7, label="True γ"
            )
            ax.axvline(
                x=min_gamma,
                color="green",
                linestyle="--",
                alpha=0.7,
                label=f"Best γ={min_gamma:.3f}",
            )
            ax.set_xlabel("γ (proliferation rate)")
            ax.set_ylabel("Loss")
            ax.set_title(f"Cross-section at D={D_true:.2f}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale("log")

            # Plot 3: Cross-section along D
            ax = axes[1, 0]
            gamma_idx = np.argmin(np.abs(gamma_grid - gamma_true))
            ax.plot(D_grid, loss_grid[gamma_idx, :], "b-", linewidth=2)
            ax.axvline(x=D_true, color="red", linestyle="--", alpha=0.7, label="True D")
            ax.axvline(
                x=min_D,
                color="green",
                linestyle="--",
                alpha=0.7,
                label=f"Best D={min_D:.3f}",
            )
            ax.set_xlabel("D (diffusion coefficient)")
            ax.set_ylabel("Loss")
            ax.set_title(f"Cross-section at γ={gamma_true:.2f}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale("log")

            # Plot 4: Statistics
            ax = axes[1, 1]
            ax.axis("off")

            textstr = (
                f"P0 = {P0:.6f}\n\n"
                + f"True parameters:\n"
                + f"  γ = {gamma_true:.3f}\n"
                + f"  D = {D_true:.3f}\n\n"
                + f"Estimated minimum:\n"
                + f"  γ = {min_gamma:.3f} (error: {gamma_error:.3f}, {gamma_error / gamma_true * 100:.1f}%)\n"
                + f"  D = {min_D:.3f} (error: {D_error:.3f}, {D_error / D_true * 100:.1f}%)\n\n"
                + f"Loss at minimum: {min_loss:.6e}"
            )

            props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
            ax.text(
                0.1,
                0.5,
                textstr,
                fontsize=11,
                verticalalignment="center",
                bbox=props,
                transform=ax.transAxes,
                family="monospace",
            )

            plt.tight_layout()

            # Save figure
            fig_path = output_dir / f"landscape_P0_{P0:.6f}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches="tight")
            plt.close()

    return results, gamma_grid, D_grid


def create_comparison_figure(results, gamma_true, D_true, P0_estimated, output_dir):
    """Create a comparison figure showing how minimum moves with P0."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    P0_values = [r["P0"] for r in results]
    min_gammas = [r["min_gamma"] for r in results]
    min_Ds = [r["min_D"] for r in results]
    gamma_errors = [r["gamma_error"] for r in results]
    D_errors = [r["D_error"] for r in results]

    # Plot 1: Minimum gamma vs P0
    ax = axes[0, 0]
    ax.plot(P0_values, min_gammas, "b-o", linewidth=2, markersize=6)
    ax.axhline(
        y=gamma_true,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"True γ={gamma_true}",
    )
    ax.axvline(
        x=P0_estimated,
        color="green",
        linestyle=":",
        alpha=0.7,
        label=f"Est. P0={P0_estimated:.6f}",
    )
    ax.set_xlabel("P0")
    ax.set_ylabel("Best fit γ")
    ax.set_title("Best fit γ vs P0")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Minimum D vs P0
    ax = axes[0, 1]
    ax.plot(P0_values, min_Ds, "b-o", linewidth=2, markersize=6)
    ax.axhline(
        y=D_true, color="red", linestyle="--", alpha=0.7, label=f"True D={D_true}"
    )
    ax.axvline(
        x=P0_estimated,
        color="green",
        linestyle=":",
        alpha=0.7,
        label=f"Est. P0={P0_estimated:.6f}",
    )
    ax.set_xlabel("P0")
    ax.set_ylabel("Best fit D")
    ax.set_title("Best fit D vs P0")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Gamma error vs P0
    ax = axes[1, 0]
    ax.plot(P0_values, gamma_errors, "r-o", linewidth=2, markersize=6)
    ax.axvline(
        x=P0_estimated,
        color="green",
        linestyle=":",
        alpha=0.7,
        label=f"Est. P0={P0_estimated:.6f}",
    )
    ax.set_xlabel("P0")
    ax.set_ylabel("γ error")
    ax.set_title("γ error vs P0")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: D error vs P0
    ax = axes[1, 1]
    ax.plot(P0_values, D_errors, "r-o", linewidth=2, markersize=6)
    ax.axvline(
        x=P0_estimated,
        color="green",
        linestyle=":",
        alpha=0.7,
        label=f"Est. P0={P0_estimated:.6f}",
    )
    ax.set_xlabel("P0")
    ax.set_ylabel("D error")
    ax.set_title("D error vs P0")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    fig_path = output_dir / "P0_comparison.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()


def analyze_single_case(
    gamma_true, D_true, base_output_dir, P0_values, create_individual=True
):
    """Analyze a single (gamma, D) combination."""

    # Create output directory
    case_dir = base_output_dir / f"gamma_{gamma_true:.2f}" / f"D_{D_true:.2f}"
    case_dir.mkdir(parents=True, exist_ok=True)

    # Generate data
    k_values, empirical_psd, P0_estimated = generate_synthetic_data(gamma_true, D_true)

    # Create landscape plots
    results, _, _ = create_landscape_plots(
        k_values,
        empirical_psd,
        gamma_true,
        D_true,
        P0_values,
        case_dir,
        create_individual,
    )

    # Create comparison figure
    create_comparison_figure(results, gamma_true, D_true, P0_estimated, case_dir)

    # Find optimal P0
    best_result = min(results, key=lambda r: r["gamma_error"] + r["D_error"])

    return {
        "gamma_true": gamma_true,
        "D_true": D_true,
        "P0_estimated": P0_estimated,
        "P0_optimal": best_result["P0"],
        "gamma_at_estimated_P0": next(
            r["min_gamma"] for r in results if abs(r["P0"] - P0_estimated) < 1e-6
        ),
        "D_at_estimated_P0": next(
            r["min_D"] for r in results if abs(r["P0"] - P0_estimated) < 1e-6
        ),
        "gamma_at_optimal_P0": best_result["min_gamma"],
        "D_at_optimal_P0": best_result["min_D"],
        "gamma_error_at_estimated": next(
            r["gamma_error"] for r in results if abs(r["P0"] - P0_estimated) < 1e-6
        ),
        "D_error_at_estimated": next(
            r["D_error"] for r in results if abs(r["P0"] - P0_estimated) < 1e-6
        ),
    }


def create_summary_report(all_results, base_output_dir):
    """Create a comprehensive summary report."""

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Extract data
    gamma_trues = [r["gamma_true"] for r in all_results]
    D_trues = [r["D_true"] for r in all_results]
    gamma_errors = [r["gamma_error_at_estimated"] for r in all_results]
    D_errors = [r["D_error_at_estimated"] for r in all_results]
    P0_ratios = [r["P0_optimal"] / r["P0_estimated"] for r in all_results]

    # Plot 1: Gamma error heatmap
    ax = axes[0, 0]
    gamma_unique = sorted(set(gamma_trues))
    D_unique = sorted(set(D_trues))
    error_matrix = np.zeros((len(gamma_unique), len(D_unique)))

    for r in all_results:
        i = gamma_unique.index(r["gamma_true"])
        j = D_unique.index(r["D_true"])
        error_matrix[i, j] = r["gamma_error_at_estimated"]

    im = ax.imshow(error_matrix, cmap="RdYlGn_r", aspect="auto", origin="lower")
    ax.set_xticks(range(len(D_unique)))
    ax.set_xticklabels([f"{d:.2f}" for d in D_unique])
    ax.set_yticks(range(len(gamma_unique)))
    ax.set_yticklabels([f"{g:.2f}" for g in gamma_unique])
    ax.set_xlabel("True D")
    ax.set_ylabel("True γ")
    ax.set_title("γ Error Across Parameter Space")
    plt.colorbar(im, ax=ax, label="γ error")

    # Plot 2: D error heatmap
    ax = axes[0, 1]
    error_matrix_D = np.zeros((len(gamma_unique), len(D_unique)))

    for r in all_results:
        i = gamma_unique.index(r["gamma_true"])
        j = D_unique.index(r["D_true"])
        error_matrix_D[i, j] = r["D_error_at_estimated"]

    im = ax.imshow(error_matrix_D, cmap="RdYlGn_r", aspect="auto", origin="lower")
    ax.set_xticks(range(len(D_unique)))
    ax.set_xticklabels([f"{d:.2f}" for d in D_unique])
    ax.set_yticks(range(len(gamma_unique)))
    ax.set_yticklabels([f"{g:.2f}" for g in gamma_unique])
    ax.set_xlabel("True D")
    ax.set_ylabel("True γ")
    ax.set_title("D Error Across Parameter Space")
    plt.colorbar(im, ax=ax, label="D error")

    # Plot 3: P0 ratio heatmap
    ax = axes[0, 2]
    ratio_matrix = np.zeros((len(gamma_unique), len(D_unique)))

    for r in all_results:
        i = gamma_unique.index(r["gamma_true"])
        j = D_unique.index(r["D_true"])
        ratio_matrix[i, j] = r["P0_optimal"] / r["P0_estimated"]

    im = ax.imshow(
        ratio_matrix, cmap="coolwarm", aspect="auto", origin="lower", vmin=0.5, vmax=1.5
    )
    ax.set_xticks(range(len(D_unique)))
    ax.set_xticklabels([f"{d:.2f}" for d in D_unique])
    ax.set_yticks(range(len(gamma_unique)))
    ax.set_yticklabels([f"{g:.2f}" for g in gamma_unique])
    ax.set_xlabel("True D")
    ax.set_ylabel("True γ")
    ax.set_title("P0 Optimal / Estimated Ratio")
    plt.colorbar(im, ax=ax, label="Ratio")

    # Plot 4: Gamma error distribution
    ax = axes[1, 0]
    ax.hist(gamma_errors, bins=20, alpha=0.7, edgecolor="black")
    ax.axvline(
        x=np.mean(gamma_errors),
        color="red",
        linestyle="--",
        label=f"Mean: {np.mean(gamma_errors):.3f}",
    )
    ax.set_xlabel("γ error")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of γ Errors")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 5: D error distribution
    ax = axes[1, 1]
    ax.hist(D_errors, bins=20, alpha=0.7, edgecolor="black")
    ax.axvline(
        x=np.mean(D_errors),
        color="red",
        linestyle="--",
        label=f"Mean: {np.mean(D_errors):.3f}",
    )
    ax.set_xlabel("D error")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of D Errors")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 6: P0 ratio distribution
    ax = axes[1, 2]
    ax.hist(P0_ratios, bins=20, alpha=0.7, edgecolor="black")
    ax.axvline(x=1.0, color="green", linestyle="--", label="Perfect estimation")
    ax.axvline(
        x=np.mean(P0_ratios),
        color="red",
        linestyle="--",
        label=f"Mean: {np.mean(P0_ratios):.3f}",
    )
    ax.set_xlabel("P0 optimal / estimated")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of P0 Ratios")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    fig_path = base_output_dir / "summary_report.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nSummary report saved to: {fig_path}")

    # Print statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total cases analyzed: {len(all_results)}")
    print(f"\nGamma errors:")
    print(f"  Mean: {np.mean(gamma_errors):.3f} ± {np.std(gamma_errors):.3f}")
    print(f"  Median: {np.median(gamma_errors):.3f}")
    print(f"  Range: [{np.min(gamma_errors):.3f}, {np.max(gamma_errors):.3f}]")

    print(f"\nD errors:")
    print(f"  Mean: {np.mean(D_errors):.3f} ± {np.std(D_errors):.3f}")
    print(f"  Median: {np.median(D_errors):.3f}")
    print(f"  Range: [{np.min(D_errors):.3f}, {np.max(D_errors):.3f}]")

    print(f"\nP0 ratios (optimal/estimated):")
    print(f"  Mean: {np.mean(P0_ratios):.3f} ± {np.std(P0_ratios):.3f}")
    print(f"  Median: {np.median(P0_ratios):.3f}")
    print(f"  Range: [{np.min(P0_ratios):.3f}, {np.max(P0_ratios):.3f}]")

    # Cases with high error
    high_gamma_error = [r for r in all_results if r["gamma_error_at_estimated"] > 0.5]
    high_D_error = [r for r in all_results if r["D_error_at_estimated"] > 1.0]

    print(f"\nCases with γ error > 0.5: {len(high_gamma_error)}/{len(all_results)}")
    print(f"Cases with D error > 1.0: {len(high_D_error)}/{len(all_results)}")
    print("=" * 80)


def main():
    """Run comprehensive grid analysis."""
    print("=" * 80)
    print("COMPREHENSIVE LOSS LANDSCAPE GRID ANALYSIS")
    print("=" * 80)
    print("\nAnalyzing parameter space:")
    print("  γ: 1.0 to 3.0 in steps of 0.25 (9 values)")
    print("  D: 1.0 to 3.0 in steps of 0.25 (9 values)")
    print("  Total: 81 parameter combinations")
    print("\nFor each combination:")
    print("  - Generating synthetic data")
    print("  - Computing loss landscapes for multiple P0 values")
    print("  - Finding optimal P0")
    print("\nThis will take approximately 30-60 minutes...")
    print("=" * 80)

    # Create output directory
    base_output_dir = Path(
        "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/loss_landscape_grid_results"
    )
    base_output_dir.mkdir(exist_ok=True)

    # Define parameter grid
    gamma_values = np.arange(1.0, 3.25, 0.25)
    D_values = np.arange(1.0, 3.25, 0.25)

    # P0 values to test
    P0_values = np.linspace(0.001, 0.02, 15)

    # Analyze all combinations
    all_results = []
    total_cases = len(gamma_values) * len(D_values)

    with tqdm(total=total_cases, desc="Analyzing parameter space") as pbar:
        for gamma_true in gamma_values:
            for D_true in D_values:
                try:
                    result = analyze_single_case(
                        gamma_true,
                        D_true,
                        base_output_dir,
                        P0_values,
                        create_individual=True,
                    )
                    all_results.append(result)
                except Exception as e:
                    print(f"\nError analyzing γ={gamma_true}, D={D_true}: {e}")

                pbar.update(1)

    # Create summary report
    print("\nCreating summary report...")
    create_summary_report(all_results, base_output_dir)

    # Save results to JSON
    import json

    results_file = base_output_dir / "grid_analysis_results.json"
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results saved to: {results_file}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nAll results saved to: {base_output_dir}")
    print("\nFolder structure:")
    print("  loss_landscape_grid_results/")
    print("    ├── summary_report.png")
    print("    ├── grid_analysis_results.json")
    print("    └── gamma_X.XX/")
    print("          └── D_X.XX/")
    print("                ├── landscape_P0_*.png")
    print("                └── P0_comparison.png")


if __name__ == "__main__":
    main()
