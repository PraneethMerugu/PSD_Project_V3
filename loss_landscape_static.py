#!/usr/bin/env python3
"""Static loss landscape visualization showing P0 effect.

Creates a series of plots showing the loss landscape at different P0 values.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from pathlib import Path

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
    k_values, empirical_psd, gamma_true, D_true, P0_values, output_dir
):
    """Create landscape plots for different P0 values."""

    # Create parameter grids
    gamma_min, gamma_max = 0.5, 4.0
    D_min, D_max = 0.5, 4.0
    n_points = 50

    gamma_grid = np.linspace(gamma_min, gamma_max, n_points)
    D_grid = np.linspace(D_min, D_max, n_points)
    gamma_mesh, D_mesh = np.meshgrid(gamma_grid, D_grid, indexing="ij")

    results = []

    for idx, P0 in enumerate(P0_values):
        print(f"Computing landscape for P0={P0:.6f} ({idx + 1}/{len(P0_values)})...")

        loss_grid = compute_loss_grid(k_values, empirical_psd, P0, gamma_grid, D_grid)
        min_gamma, min_D, min_loss = find_minimum(loss_grid, gamma_grid, D_grid)

        # Compute errors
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
                "loss_grid": loss_grid,
            }
        )

        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        log_loss = np.log10(loss_grid + 1e-10)

        # Plot 1: 2D Contour
        ax = axes[0, 0]
        contour = ax.contourf(gamma_mesh, D_mesh, log_loss, levels=20, cmap="viridis")
        ax.contour(
            gamma_mesh,
            D_mesh,
            log_loss,
            levels=10,
            colors="white",
            alpha=0.3,
            linewidths=0.5,
        )
        ax.plot(gamma_true, D_true, "r*", markersize=20, label="True (γ, D)", zorder=5)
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
        ax.axvline(x=gamma_true, color="red", linestyle="--", alpha=0.7, label="True γ")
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

        print(f"  Saved: {fig_path}")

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
        label=f"Estimated P0={P0_estimated:.6f}",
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
        label=f"Estimated P0={P0_estimated:.6f}",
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
        label=f"Estimated P0={P0_estimated:.6f}",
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
        label=f"Estimated P0={P0_estimated:.6f}",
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

    print(f"\nSaved comparison figure: {fig_path}")


def find_optimal_P0(results, gamma_true, D_true):
    """Find the P0 value that gives the best parameter estimates."""
    best_result = min(results, key=lambda r: r["gamma_error"] + r["D_error"])

    print("\n" + "=" * 80)
    print("OPTIMAL P0 ANALYSIS")
    print("=" * 80)
    print(f"\nTrue parameters: γ={gamma_true:.3f}, D={D_true:.3f}")
    print(f"\nOptimal P0: {best_result['P0']:.6f}")
    print(f"  Best fit: γ={best_result['min_gamma']:.3f}, D={best_result['min_D']:.3f}")
    print(
        f"  γ error: {best_result['gamma_error']:.3f} ({best_result['gamma_error'] / gamma_true * 100:.1f}%)"
    )
    print(
        f"  D error: {best_result['D_error']:.3f} ({best_result['D_error'] / D_true * 100:.1f}%)"
    )
    print(f"  Loss: {best_result['min_loss']:.6e}")

    return best_result["P0"]


def main():
    """Generate loss landscape visualizations."""
    print("=" * 80)
    print("STATIC LOSS LANDSCAPE VISUALIZATION")
    print("=" * 80)

    # Test parameters
    gamma_true = 2.0
    D_true = 2.0

    print(f"\nTrue parameters: γ={gamma_true}, D={D_true}")

    # Generate data
    print("\nGenerating synthetic data...")
    k_values, empirical_psd, P0_estimated = generate_synthetic_data(gamma_true, D_true)
    print(f"P0 estimated by IntegralP0Estimator: {P0_estimated:.6f}")

    # Create output directory
    output_dir = Path(
        "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/loss_landscape_results"
    )
    output_dir.mkdir(exist_ok=True)

    # Test range of P0 values around the estimated one
    P0_values = np.linspace(0.001, 0.02, 20)

    print(f"\nComputing loss landscapes for {len(P0_values)} P0 values...")
    print("This may take a few minutes...")

    # Create landscape plots
    results, gamma_grid, D_grid = create_landscape_plots(
        k_values, empirical_psd, gamma_true, D_true, P0_values, output_dir
    )

    # Create comparison figure
    create_comparison_figure(results, gamma_true, D_true, P0_estimated, output_dir)

    # Find optimal P0
    optimal_P0 = find_optimal_P0(results, gamma_true, D_true)

    # Summary
    print("\n" + "=" * 80)
    print("KEY FINDINGS")
    print("=" * 80)
    print(f"\n1. Estimated P0: {P0_estimated:.6f}")
    print(f"2. Optimal P0:   {optimal_P0:.6f}")
    print(f"3. Ratio:        {optimal_P0 / P0_estimated:.2f}x")

    if abs(optimal_P0 - P0_estimated) / P0_estimated > 0.1:
        print("\n⚠️  The IntegralP0Estimator is significantly biased!")
        print("   The 'optimal' P0 differs from the estimated P0 by more than 10%.")
        print("\n   This explains why parameter fitting is biased:")
        print("   - Fixed P0 forces optimizer to compensate with wrong γ and D")
        print("   - Joint P0-γ-D fitting would be more accurate")
    else:
        print("\n✓ The IntegralP0Estimator provides a reasonable P0 estimate.")

    print(f"\nAll plots saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
