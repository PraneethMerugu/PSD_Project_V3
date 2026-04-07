#!/usr/bin/env python3
"""Interactive loss landscape visualization with P0 slider.

Shows how the loss landscape changes with different P0 values,
revealing why parameter fitting is biased when P0 is fixed.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import jax
import jax.numpy as jnp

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
        fitter=None,  # Not needed for data generation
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
            # Compute analytical PSD
            ana_psd = analytical_psd(
                k=jnp.array(k_values), gamma=float(gamma), D=float(D), P0=float(P0)
            )
            log_ana = np.log(np.maximum(np.array(ana_psd), 1e-10))

            # MSE loss
            loss = np.mean((log_emp - log_ana) ** 2)
            loss_grid[i, j] = loss

    return loss_grid


def find_minimum(loss_grid, gamma_grid, D_grid):
    """Find the minimum in the loss grid."""
    min_idx = np.unravel_index(np.argmin(loss_grid), loss_grid.shape)
    min_gamma = gamma_grid[min_idx[0]]
    min_D = D_grid[min_idx[1]]
    min_loss = loss_grid[min_idx]
    return min_gamma, min_D, min_loss


def create_interactive_plot(gamma_true, D_true):
    """Create interactive visualization with P0 slider."""
    print(f"Generating data for γ={gamma_true}, D={D_true}...")
    k_values, empirical_psd, P0_estimated = generate_synthetic_data(gamma_true, D_true)
    print(f"P0 estimated by IntegralP0Estimator: {P0_estimated:.6f}")

    # Create parameter grids
    gamma_min, gamma_max = 0.5, 4.0
    D_min, D_max = 0.5, 4.0
    n_points = 50

    gamma_grid = np.linspace(gamma_min, gamma_max, n_points)
    D_grid = np.linspace(D_min, D_max, n_points)

    # Initial P0 value (from estimator)
    P0_initial = P0_estimated

    # Compute initial loss landscape
    print("Computing initial loss landscape...")
    loss_grid = compute_loss_grid(
        k_values, empirical_psd, P0_initial, gamma_grid, D_grid
    )

    # Create figure
    fig = plt.figure(figsize=(16, 10))

    # Main 3D plot
    ax_3d = fig.add_subplot(2, 2, 1, projection="3d")
    gamma_mesh, D_mesh = np.meshgrid(gamma_grid, D_grid, indexing="ij")

    # Use log scale for loss to see structure better
    log_loss = np.log10(loss_grid + 1e-10)

    surf = ax_3d.plot_surface(
        gamma_mesh, D_mesh, log_loss, cmap="viridis", alpha=0.8, edgecolor="none"
    )
    ax_3d.set_xlabel("γ (proliferation rate)")
    ax_3d.set_ylabel("D (diffusion coefficient)")
    ax_3d.set_zlabel("log₁₀(Loss)")
    ax_3d.set_title("Loss Landscape (3D)")

    # Mark true minimum
    min_gamma, min_D, min_loss = find_minimum(loss_grid, gamma_grid, D_grid)
    min_idx_gamma = np.argmin(np.abs(gamma_grid - gamma_true))
    min_idx_D = np.argmin(np.abs(D_grid - D_true))
    true_loss = loss_grid[min_idx_gamma, min_idx_D]

    ax_3d.scatter(
        [gamma_true],
        [D_true],
        [np.log10(true_loss + 1e-10)],
        color="red",
        s=100,
        marker="*",
        label="True params",
        zorder=5,
    )
    ax_3d.scatter(
        [min_gamma],
        [min_D],
        [np.log10(min_loss + 1e-10)],
        color="green",
        s=100,
        marker="x",
        label="Minimum",
        zorder=5,
    )
    ax_3d.legend()

    # 2D contour plot
    ax_contour = fig.add_subplot(2, 2, 2)
    contour = ax_contour.contourf(
        gamma_mesh, D_mesh, log_loss, levels=20, cmap="viridis"
    )
    ax_contour.contour(
        gamma_mesh,
        D_mesh,
        log_loss,
        levels=10,
        colors="white",
        alpha=0.3,
        linewidths=0.5,
    )
    ax_contour.plot(gamma_true, D_true, "r*", markersize=15, label="True (γ, D)")
    ax_contour.plot(min_gamma, min_D, "gx", markersize=15, label="Minimum")
    ax_contour.set_xlabel("γ (proliferation rate)")
    ax_contour.set_ylabel("D (diffusion coefficient)")
    ax_contour.set_title("Loss Landscape (2D Contours)")
    ax_contour.legend()
    plt.colorbar(contour, ax=ax_contour, label="log₁₀(Loss)")

    # Cross-section along gamma (fixed D=true_D)
    ax_gamma_slice = fig.add_subplot(2, 2, 3)
    D_idx = np.argmin(np.abs(D_grid - D_true))
    ax_gamma_slice.plot(
        gamma_grid, loss_grid[:, D_idx], "b-", linewidth=2, label=f"D={D_true:.2f}"
    )
    ax_gamma_slice.axvline(
        x=gamma_true, color="red", linestyle="--", alpha=0.7, label="True γ"
    )
    ax_gamma_slice.axvline(
        x=min_gamma, color="green", linestyle="--", alpha=0.7, label="Best γ"
    )
    ax_gamma_slice.set_xlabel("γ (proliferation rate)")
    ax_gamma_slice.set_ylabel("Loss")
    ax_gamma_slice.set_title(f"Cross-section at D={D_true:.2f}")
    ax_gamma_slice.legend()
    ax_gamma_slice.grid(True, alpha=0.3)

    # Cross-section along D (fixed gamma=true_gamma)
    ax_D_slice = fig.add_subplot(2, 2, 4)
    gamma_idx = np.argmin(np.abs(gamma_grid - gamma_true))
    ax_D_slice.plot(
        D_grid, loss_grid[gamma_idx, :], "b-", linewidth=2, label=f"γ={gamma_true:.2f}"
    )
    ax_D_slice.axvline(x=D_true, color="red", linestyle="--", alpha=0.7, label="True D")
    ax_D_slice.axvline(
        x=min_D, color="green", linestyle="--", alpha=0.7, label="Best D"
    )
    ax_D_slice.set_xlabel("D (diffusion coefficient)")
    ax_D_slice.set_ylabel("Loss")
    ax_D_slice.set_title(f"Cross-section at γ={gamma_true:.2f}")
    ax_D_slice.legend()
    ax_D_slice.grid(True, alpha=0.3)

    # Add text box with current info
    textstr = (
        f"P0 = {P0_initial:.6f}\n"
        + f"True: γ={gamma_true:.3f}, D={D_true:.3f}\n"
        + f"Minimum: γ={min_gamma:.3f}, D={min_D:.3f}\n"
        + f"γ error: {abs(min_gamma - gamma_true):.3f} ({abs(min_gamma - gamma_true) / gamma_true * 100:.1f}%)\n"
        + f"D error: {abs(min_D - D_true):.3f} ({abs(min_D - D_true) / D_true * 100:.1f}%)\n"
        + f"Loss at min: {min_loss:.6e}"
    )

    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
    text_box = fig.text(
        0.02,
        0.02,
        textstr,
        fontsize=10,
        verticalalignment="bottom",
        bbox=props,
        transform=fig.transFigure,
    )

    # Add slider
    ax_slider = plt.axes([0.15, 0.02, 0.65, 0.03])
    P0_slider = Slider(
        ax=ax_slider,
        label="P0",
        valmin=0.001,
        valmax=0.05,
        valinit=P0_initial,
        valstep=0.0005,
    )

    def update(val):
        """Update plots when slider changes."""
        P0_new = P0_slider.val

        # Recompute loss landscape
        loss_grid_new = compute_loss_grid(
            k_values, empirical_psd, P0_new, gamma_grid, D_grid
        )
        log_loss_new = np.log10(loss_grid_new + 1e-10)

        # Find new minimum
        min_gamma_new, min_D_new, min_loss_new = find_minimum(
            loss_grid_new, gamma_grid, D_grid
        )

        # Update 3D plot
        ax_3d.clear()
        surf = ax_3d.plot_surface(
            gamma_mesh,
            D_mesh,
            log_loss_new,
            cmap="viridis",
            alpha=0.8,
            edgecolor="none",
        )
        ax_3d.set_xlabel("γ (proliferation rate)")
        ax_3d.set_ylabel("D (diffusion coefficient)")
        ax_3d.set_zlabel("log₁₀(Loss)")
        ax_3d.set_title("Loss Landscape (3D)")

        # Mark points
        min_idx_gamma = np.argmin(np.abs(gamma_grid - gamma_true))
        min_idx_D = np.argmin(np.abs(D_grid - D_true))
        true_loss_new = loss_grid_new[min_idx_gamma, min_idx_D]

        ax_3d.scatter(
            [gamma_true],
            [D_true],
            [np.log10(true_loss_new + 1e-10)],
            color="red",
            s=100,
            marker="*",
            label="True params",
            zorder=5,
        )
        ax_3d.scatter(
            [min_gamma_new],
            [min_D_new],
            [np.log10(min_loss_new + 1e-10)],
            color="green",
            s=100,
            marker="x",
            label="Minimum",
            zorder=5,
        )
        ax_3d.legend()

        # Update contour plot
        ax_contour.clear()
        contour = ax_contour.contourf(
            gamma_mesh, D_mesh, log_loss_new, levels=20, cmap="viridis"
        )
        ax_contour.contour(
            gamma_mesh,
            D_mesh,
            log_loss_new,
            levels=10,
            colors="white",
            alpha=0.3,
            linewidths=0.5,
        )
        ax_contour.plot(gamma_true, D_true, "r*", markersize=15, label="True (γ, D)")
        ax_contour.plot(min_gamma_new, min_D_new, "gx", markersize=15, label="Minimum")
        ax_contour.set_xlabel("γ (proliferation rate)")
        ax_contour.set_ylabel("D (diffusion coefficient)")
        ax_contour.set_title("Loss Landscape (2D Contours)")
        ax_contour.legend()

        # Update gamma cross-section
        ax_gamma_slice.clear()
        D_idx = np.argmin(np.abs(D_grid - D_true))
        ax_gamma_slice.plot(
            gamma_grid,
            loss_grid_new[:, D_idx],
            "b-",
            linewidth=2,
            label=f"D={D_true:.2f}",
        )
        ax_gamma_slice.axvline(
            x=gamma_true, color="red", linestyle="--", alpha=0.7, label="True γ"
        )
        ax_gamma_slice.axvline(
            x=min_gamma_new, color="green", linestyle="--", alpha=0.7, label="Best γ"
        )
        ax_gamma_slice.set_xlabel("γ (proliferation rate)")
        ax_gamma_slice.set_ylabel("Loss")
        ax_gamma_slice.set_title(f"Cross-section at D={D_true:.2f}")
        ax_gamma_slice.legend()
        ax_gamma_slice.grid(True, alpha=0.3)

        # Update D cross-section
        ax_D_slice.clear()
        gamma_idx = np.argmin(np.abs(gamma_grid - gamma_true))
        ax_D_slice.plot(
            D_grid,
            loss_grid_new[gamma_idx, :],
            "b-",
            linewidth=2,
            label=f"γ={gamma_true:.2f}",
        )
        ax_D_slice.axvline(
            x=D_true, color="red", linestyle="--", alpha=0.7, label="True D"
        )
        ax_D_slice.axvline(
            x=min_D_new, color="green", linestyle="--", alpha=0.7, label="Best D"
        )
        ax_D_slice.set_xlabel("D (diffusion coefficient)")
        ax_D_slice.set_ylabel("Loss")
        ax_D_slice.set_title(f"Cross-section at γ={gamma_true:.2f}")
        ax_D_slice.legend()
        ax_D_slice.grid(True, alpha=0.3)

        # Update text box
        textstr_new = (
            f"P0 = {P0_new:.6f}\n"
            + f"True: γ={gamma_true:.3f}, D={D_true:.3f}\n"
            + f"Minimum: γ={min_gamma_new:.3f}, D={min_D_new:.3f}\n"
            + f"γ error: {abs(min_gamma_new - gamma_true):.3f} ({abs(min_gamma_new - gamma_true) / gamma_true * 100:.1f}%)\n"
            + f"D error: {abs(min_D_new - D_true):.3f} ({abs(min_D_new - D_true) / D_true * 100:.1f}%)\n"
            + f"Loss at min: {min_loss_new:.6e}"
        )
        text_box.set_text(textstr_new)

        fig.canvas.draw_idle()

    P0_slider.on_changed(update)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.show()

    print("\nInstructions:")
    print("- Drag the P0 slider to see how the loss landscape changes")
    print("- Red star = true parameter values")
    print("- Green x = current minimum")
    print("- Watch how the minimum moves as P0 changes!")


def main():
    """Run interactive visualization."""
    print("=" * 80)
    print("INTERACTIVE LOSS LANDSCAPE VISUALIZATION")
    print("=" * 80)
    print("\nThis will create an interactive plot showing how the loss landscape")
    print("changes with different P0 values.")
    print("\nTest case: γ=2.0, D=2.0 (the 'sweet spot' where single-stage works best)")
    print("=" * 80)

    # Use γ=2.0, D=2.0 as the test case
    gamma_true = 2.0
    D_true = 2.0

    create_interactive_plot(gamma_true, D_true)


if __name__ == "__main__":
    main()
