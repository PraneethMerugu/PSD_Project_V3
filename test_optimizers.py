#!/usr/bin/env python3
"""Test different optax optimizers for PSD parameter fitting.

Compares:
- Levenberg-Marquardt (current)
- Adam
- AdamW
- RMSProp
- SGD with momentum
- L-BFGS (if available)
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Tuple, Callable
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
import optax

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


def compute_loss(params, k_values, empirical_psd, P0, gamma_bounds, D_bounds):
    """Compute MSE loss for given parameters."""
    gamma = _decode(params[0], gamma_bounds[0], gamma_bounds[1])
    D = _decode(params[1], D_bounds[0], D_bounds[1])

    ana_psd = analytical_psd(k=k_values, gamma=gamma, D=D, P0=P0)
    log_ana = jnp.log(jnp.maximum(ana_psd, 1e-10))
    log_emp = jnp.log(jnp.maximum(empirical_psd, 1e-10))

    return jnp.mean((log_emp - log_ana) ** 2)


def fit_with_levenberg_marquardt(
    k_values,
    empirical_psd,
    P0,
    gamma_bounds=(0.5, 4.0),
    D_bounds=(0.5, 4.0),
    max_steps=1000,
):
    """Fit using Levenberg-Marquardt (current method)."""
    fitter = OptimistixFitter(
        P0=float(P0), config=OptimizationConfig(max_steps=max_steps, tol=1e-6)
    )
    result = fitter.fit(empirical_psd, k_values)

    return {
        "gamma": float(result.params[0]),
        "D": float(result.params[1]),
        "loss": float(result.loss),
        "converged": bool(result.converged),
        "steps": max_steps,
    }


def fit_with_optax_optimizer(
    optimizer_name: str,
    optimizer,
    k_values,
    empirical_psd,
    P0,
    gamma_bounds=(0.5, 4.0),
    D_bounds=(0.5, 4.0),
    max_steps=1000,
    learning_rate=0.01,
):
    """Fit using an optax optimizer."""
    # Initial parameters (encoded)
    gamma_init = (gamma_bounds[0] + gamma_bounds[1]) / 2.0
    D_init = (D_bounds[0] + D_bounds[1]) / 2.0
    params = jnp.array(
        [
            _encode(gamma_init, gamma_bounds[0], gamma_bounds[1]),
            _encode(D_init, D_bounds[0], D_bounds[1]),
        ]
    )

    # Initialize optimizer state
    opt_state = optimizer.init(params)

    # Training loop
    losses = []
    best_params = params
    best_loss = float("inf")

    for step in range(max_steps):
        # Compute loss and gradients
        loss, grads = jax.value_and_grad(compute_loss)(
            params, k_values, empirical_psd, P0, gamma_bounds, D_bounds
        )

        loss_val = float(loss)
        losses.append(loss_val)

        # Track best
        if loss_val < best_loss:
            best_loss = loss_val
            best_params = params

        # Check convergence
        if step > 50 and np.std(losses[-50:]) < 1e-8:
            break

        # Update parameters
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    # Decode best parameters
    best_gamma = float(_decode(best_params[0], gamma_bounds[0], gamma_bounds[1]))
    best_D = float(_decode(best_params[1], D_bounds[0], D_bounds[1]))

    return {
        "gamma": best_gamma,
        "D": best_D,
        "loss": best_loss,
        "converged": step < max_steps - 1,
        "steps": step + 1,
        "loss_history": losses,
    }


def fit_with_adam(
    k_values,
    empirical_psd,
    P0,
    gamma_bounds=(0.5, 4.0),
    D_bounds=(0.5, 4.0),
    max_steps=1000,
):
    """Fit using Adam optimizer."""
    optimizer = optax.adam(learning_rate=0.01)
    return fit_with_optax_optimizer(
        "Adam",
        optimizer,
        k_values,
        empirical_psd,
        P0,
        gamma_bounds,
        D_bounds,
        max_steps,
    )


def fit_with_adamw(
    k_values,
    empirical_psd,
    P0,
    gamma_bounds=(0.5, 4.0),
    D_bounds=(0.5, 4.0),
    max_steps=1000,
):
    """Fit using AdamW optimizer."""
    optimizer = optax.adamw(learning_rate=0.01, weight_decay=0.01)
    return fit_with_optax_optimizer(
        "AdamW",
        optimizer,
        k_values,
        empirical_psd,
        P0,
        gamma_bounds,
        D_bounds,
        max_steps,
    )


def fit_with_rmsprop(
    k_values,
    empirical_psd,
    P0,
    gamma_bounds=(0.5, 4.0),
    D_bounds=(0.5, 4.0),
    max_steps=1000,
):
    """Fit using RMSProp optimizer."""
    optimizer = optax.rmsprop(learning_rate=0.01)
    return fit_with_optax_optimizer(
        "RMSProp",
        optimizer,
        k_values,
        empirical_psd,
        P0,
        gamma_bounds,
        D_bounds,
        max_steps,
    )


def fit_with_sgd_momentum(
    k_values,
    empirical_psd,
    P0,
    gamma_bounds=(0.5, 4.0),
    D_bounds=(0.5, 4.0),
    max_steps=1000,
):
    """Fit using SGD with momentum."""
    optimizer = optax.sgd(learning_rate=0.05, momentum=0.9)
    return fit_with_optax_optimizer(
        "SGD+momentum",
        optimizer,
        k_values,
        empirical_psd,
        P0,
        gamma_bounds,
        D_bounds,
        max_steps,
    )


def fit_with_adabelief(
    k_values,
    empirical_psd,
    P0,
    gamma_bounds=(0.5, 4.0),
    D_bounds=(0.5, 4.0),
    max_steps=1000,
):
    """Fit using AdaBelief optimizer (often better for non-stationary objectives)."""
    optimizer = optax.adabelief(learning_rate=0.01)
    return fit_with_optax_optimizer(
        "AdaBelief",
        optimizer,
        k_values,
        empirical_psd,
        P0,
        gamma_bounds,
        D_bounds,
        max_steps,
    )


def test_single_case(gamma_true: float, D_true: float):
    """Test all optimizers on a single parameter set."""
    print(f"\n{'=' * 80}")
    print(f"Testing optimizers: γ={gamma_true}, D={D_true}")
    print(f"{'=' * 80}")

    # Generate data
    k_values, empirical_psd, P0 = generate_synthetic_data(gamma_true, D_true)

    results = {"true": {"gamma": gamma_true, "D": D_true}, "optimizers": {}}

    # Test each optimizer
    optimizers_to_test = [
        ("Levenberg-Marquardt", fit_with_levenberg_marquardt),
        ("Adam", fit_with_adam),
        ("AdamW", fit_with_adamw),
        ("RMSProp", fit_with_rmsprop),
        ("SGD+momentum", fit_with_sgd_momentum),
        ("AdaBelief", fit_with_adabelief),
    ]

    for name, fit_func in optimizers_to_test:
        print(f"\n  Testing {name}...")
        try:
            result = fit_func(k_values, empirical_psd, P0)

            # Calculate errors
            result["gamma_error"] = abs(result["gamma"] - gamma_true)
            result["D_error"] = abs(result["D"] - D_true)
            result["gamma_error_pct"] = result["gamma_error"] / gamma_true * 100
            result["D_error_pct"] = (
                result["D_error"] / D_true * 100 if D_true > 0 else 0
            )
            result["total_error"] = result["gamma_error_pct"] + result["D_error_pct"]

            results["optimizers"][name] = result

            print(
                f"    γ={result['gamma']:.3f} (err={result['gamma_error_pct']:.1f}%), "
                f"D={result['D']:.3f} (err={result['D_error_pct']:.1f}%), "
                f"loss={result['loss']:.6e}, steps={result['steps']}"
            )
        except Exception as e:
            print(f"    ERROR: {e}")
            results["optimizers"][name] = {
                "error": str(e),
                "gamma": 0.0,
                "D": 0.0,
                "loss": float("inf"),
                "gamma_error_pct": 100,
                "D_error_pct": 100,
                "total_error": 200,
            }

    # Find best optimizer
    valid_results = {k: v for k, v in results["optimizers"].items() if "error" not in v}
    if valid_results:
        best_optimizer = min(valid_results.items(), key=lambda x: x[1]["total_error"])
        results["best_optimizer"] = best_optimizer[0]
        results["best_total_error"] = best_optimizer[1]["total_error"]
        print(
            f"\n  ✓ Best optimizer: {best_optimizer[0]} "
            f"(total error={best_optimizer[1]['total_error']:.1f}%)"
        )

    return results


def create_comparison_plot(all_results, output_path):
    """Create comprehensive optimizer comparison visualization."""
    optimizer_names = list(all_results[0]["optimizers"].keys())
    n_optimizers = len(optimizer_names)
    n_cases = len(all_results)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Colors for each optimizer
    colors = plt.cm.tab10(np.linspace(0, 1, n_optimizers))

    # Extract data for plotting
    gamma_errors = {name: [] for name in optimizer_names}
    D_errors = {name: [] for name in optimizer_names}
    total_errors = {name: [] for name in optimizer_names}
    losses = {name: [] for name in optimizer_names}
    steps = {name: [] for name in optimizer_names}

    for result in all_results:
        for name in optimizer_names:
            if "error" not in result["optimizers"][name]:
                gamma_errors[name].append(result["optimizers"][name]["gamma_error_pct"])
                D_errors[name].append(result["optimizers"][name]["D_error_pct"])
                total_errors[name].append(result["optimizers"][name]["total_error"])
                losses[name].append(result["optimizers"][name]["loss"])
                steps[name].append(result["optimizers"][name]["steps"])

    # Plot 1: Mean gamma error by optimizer
    ax = axes[0, 0]
    means = [
        np.mean(gamma_errors[name]) if gamma_errors[name] else 100
        for name in optimizer_names
    ]
    stds = [
        np.std(gamma_errors[name]) if gamma_errors[name] else 0
        for name in optimizer_names
    ]
    bars = ax.bar(
        range(n_optimizers), means, yerr=stds, capsize=5, color=colors, alpha=0.7
    )
    ax.set_xticks(range(n_optimizers))
    ax.set_xticklabels(optimizer_names, rotation=45, ha="right")
    ax.set_ylabel("Mean γ error (%)")
    ax.set_title("Gamma Error by Optimizer")
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 2: Mean D error by optimizer
    ax = axes[0, 1]
    means = [
        np.mean(D_errors[name]) if D_errors[name] else 100 for name in optimizer_names
    ]
    stds = [np.std(D_errors[name]) if D_errors[name] else 0 for name in optimizer_names]
    bars = ax.bar(
        range(n_optimizers), means, yerr=stds, capsize=5, color=colors, alpha=0.7
    )
    ax.set_xticks(range(n_optimizers))
    ax.set_xticklabels(optimizer_names, rotation=45, ha="right")
    ax.set_ylabel("Mean D error (%)")
    ax.set_title("D Error by Optimizer")
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 3: Mean total error by optimizer
    ax = axes[0, 2]
    means = [
        np.mean(total_errors[name]) if total_errors[name] else 200
        for name in optimizer_names
    ]
    stds = [
        np.std(total_errors[name]) if total_errors[name] else 0
        for name in optimizer_names
    ]
    bars = ax.bar(
        range(n_optimizers), means, yerr=stds, capsize=5, color=colors, alpha=0.7
    )
    ax.set_xticks(range(n_optimizers))
    ax.set_xticklabels(optimizer_names, rotation=45, ha="right")
    ax.set_ylabel("Mean total error (%)")
    ax.set_title("Total Error by Optimizer (lower is better)")
    ax.grid(True, alpha=0.3, axis="y")

    # Highlight best
    best_idx = np.argmin(means)
    bars[best_idx].set_edgecolor("green")
    bars[best_idx].set_linewidth(3)

    # Plot 4: Mean loss by optimizer
    ax = axes[1, 0]
    means = [np.mean(losses[name]) if losses[name] else 1.0 for name in optimizer_names]
    bars = ax.bar(range(n_optimizers), means, color=colors, alpha=0.7)
    ax.set_xticks(range(n_optimizers))
    ax.set_xticklabels(optimizer_names, rotation=45, ha="right")
    ax.set_ylabel("Mean loss")
    ax.set_title("Final Loss by Optimizer")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 5: Mean steps to convergence
    ax = axes[1, 1]
    means = [np.mean(steps[name]) if steps[name] else 1000 for name in optimizer_names]
    bars = ax.bar(range(n_optimizers), means, color=colors, alpha=0.7)
    ax.set_xticks(range(n_optimizers))
    ax.set_xticklabels(optimizer_names, rotation=45, ha="right")
    ax.set_ylabel("Mean steps")
    ax.set_title("Steps to Convergence")
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 6: Win count
    ax = axes[1, 2]
    wins = {name: 0 for name in optimizer_names}
    for result in all_results:
        if "best_optimizer" in result:
            wins[result["best_optimizer"]] += 1

    win_counts = [wins[name] for name in optimizer_names]
    bars = ax.bar(range(n_optimizers), win_counts, color=colors, alpha=0.7)
    ax.set_xticks(range(n_optimizers))
    ax.set_xticklabels(optimizer_names, rotation=45, ha="right")
    ax.set_ylabel("Number of wins")
    ax.set_title("Win Count (lowest total error)")
    ax.grid(True, alpha=0.3, axis="y")

    # Add text
    for i, val in enumerate(win_counts):
        if val > 0:
            ax.text(
                i,
                val + 0.1,
                str(val),
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nComparison plot saved to: {output_path}")
    plt.close()

    return wins


def main():
    """Run optimizer comparison tests."""
    print("=" * 80)
    print("OPTIMIZER COMPARISON TEST")
    print("=" * 80)
    print("Comparing:")
    print("  - Levenberg-Marquardt (current)")
    print("  - Adam")
    print("  - AdamW")
    print("  - RMSProp")
    print("  - SGD + momentum")
    print("  - AdaBelief")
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
        result = test_single_case(gamma_true, D_true)
        all_results.append(result)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    optimizer_names = list(all_results[0]["optimizers"].keys())

    for name in optimizer_names:
        gamma_errors = []
        D_errors = []
        total_errors = []

        for result in all_results:
            if "error" not in result["optimizers"][name]:
                gamma_errors.append(result["optimizers"][name]["gamma_error_pct"])
                D_errors.append(result["optimizers"][name]["D_error_pct"])
                total_errors.append(result["optimizers"][name]["total_error"])

        if gamma_errors:
            print(f"\n{name}:")
            print(
                f"  Mean γ error: {np.mean(gamma_errors):.1f}% ± {np.std(gamma_errors):.1f}%"
            )
            print(f"  Mean D error: {np.mean(D_errors):.1f}% ± {np.std(D_errors):.1f}%")
            print(f"  Mean total error: {np.mean(total_errors):.1f}%")

    # Win counts
    wins = {}
    for result in all_results:
        if "best_optimizer" in result:
            wins[result["best_optimizer"]] = wins.get(result["best_optimizer"], 0) + 1

    print(f"\nWin count:")
    for name, count in sorted(wins.items(), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {count}/{len(all_results)}")

    # Save results
    output_dir = Path(
        "/Users/praneethmerugu/Documents/Jiang/PSD_Project_V3/optimizer_results"
    )
    output_dir.mkdir(exist_ok=True)

    results_file = (
        output_dir
        / f"optimizer_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    # Convert to serializable format
    serializable_results = []
    for r in all_results:
        sr = {
            "true": r["true"],
            "best_optimizer": r.get("best_optimizer", "N/A"),
            "optimizers": {},
        }
        for opt_name, opt_result in r["optimizers"].items():
            sr["optimizers"][opt_name] = {
                k: v
                for k, v in opt_result.items()
                if k != "loss_history"  # Exclude long arrays
            }
        serializable_results.append(sr)

    with open(results_file, "w") as f:
        json.dump(serializable_results, f, indent=2)
    print(f"\nResults saved to: {results_file}")

    # Create comparison plot
    plot_file = output_dir / "optimizer_comparison.png"
    create_comparison_plot(all_results, plot_file)

    print("\n" + "=" * 80)
    best_optimizer = max(wins.items(), key=lambda x: x[1])
    print(
        f"✓ BEST OPTIMIZER: {best_optimizer[0]} ({best_optimizer[1]}/{len(all_results)} wins)"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
