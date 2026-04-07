"""Validation and profiling of JAX vs SciPy Bessel functions j0.

This script compares the accuracy and performance of:
1. scipy.special.j0 (CPU, via callback)
2. jax.scipy.special.bessel_jn with various n_iter values (JIT-compatible)

Use this to determine if switching from pure_callback to native JAX Bessel
functions is appropriate for your power spectral density calculations.
"""

import time
import timeit
import functools
from typing import Callable

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0 as scipy_j0

# Enable float64 for JAX (needed for accurate Bessel function computation)
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import bessel_jn as jax_bessel_jn


# =============================================================================
# Configuration
# =============================================================================

# Test range matching your PSD pipeline's kr_matrix values
K_MIN = 0.01
K_MAX = 10.0
NUM_K = 100
R_MAX = 100.0
DR = 1.0

# Derived parameters matching spectrum.py correlation bins
NUM_R_BINS = int(R_MAX / DR)  # ~100 bins
X_MIN = K_MIN * DR / 2.0  # ~0.005
X_MAX = K_MAX * R_MAX  # ~1000.0

# Iteration counts to test for JAX bessel_jn
N_ITER_VALUES = [10, 25, 50, 75, 100, 150, 200, 300, 500]

# Number of test points (log-spaced like your k_values)
NUM_TEST_POINTS = 10000

# Random seed for reproducibility
RANDOM_SEED = 42


# =============================================================================
# Helper Functions
# =============================================================================


def generate_test_values(x_min: float, x_max: float, n: int) -> np.ndarray:
    """Generate log-spaced test values matching kr_matrix distribution."""
    return np.geomspace(max(x_min, 1e-10), x_max, n)


def jax_j0(x: jnp.ndarray, n_iter: int = 50) -> jnp.ndarray:
    """Wrapper to extract j0 from JAX bessel_jn (returns array of orders 0..v)."""
    # bessel_jn returns shape (v+1, ...) where index 0 is order 0
    # Ensure float64 for accuracy
    x = jnp.asarray(x, dtype=jnp.float64)
    result = jax_bessel_jn(x, v=0, n_iter=n_iter)
    return result[0] if result.ndim > 0 else result


# JIT-compile for fair performance comparison
jax_j0_jit = jax.jit(jax_j0, static_argnums=(1,))


def compute_relative_error(ground_truth: np.ndarray, test_values: np.ndarray) -> dict:
    """Compute error metrics between two arrays."""
    abs_diff = np.abs(ground_truth - test_values)
    rel_diff = abs_diff / (np.abs(ground_truth) + 1e-300)  # Avoid div by zero

    return {
        "max_abs_error": np.max(abs_diff),
        "mean_abs_error": np.mean(abs_diff),
        "max_rel_error": np.max(rel_diff),
        "mean_rel_error": np.mean(rel_diff),
        "rmse": np.sqrt(np.mean(abs_diff**2)),
    }


# =============================================================================
# Accuracy Validation
# =============================================================================


def validate_accuracy():
    """Compare JAX bessel_jn accuracy against SciPy j0 for various n_iter."""
    print("=" * 70)
    print("ACCURACY VALIDATION: JAX bessel_jn vs SciPy j0")
    print("=" * 70)

    # Generate test values matching your PSD pipeline
    x_test = generate_test_values(X_MIN, X_MAX, NUM_TEST_POINTS)
    print(f"\nTest range: [{X_MIN:.2e}, {X_MAX:.2f}] ({NUM_TEST_POINTS} points)")
    print(f"Matching kr_matrix range in your PSD pipeline\n")

    # Ground truth from SciPy
    scipy_result = scipy_j0(x_test)

    # Test JAX with different n_iter values
    results = {}

    print(
        f"{'n_iter':<10} {'Max Abs Error':<15} {'Mean Abs Error':<15} {'Max Rel Error':<15} {'Mean Rel Error':<15}"
    )
    print("-" * 80)

    for n_iter in N_ITER_VALUES:
        jax_result = np.array(jax_j0(jnp.array(x_test), n_iter=n_iter))
        errors = compute_relative_error(scipy_result, jax_result)
        results[n_iter] = errors

        print(
            f"{n_iter:<10} {errors['max_abs_error']:<15.2e} {errors['mean_abs_error']:<15.2e} "
            f"{errors['max_rel_error']:<15.2e} {errors['mean_rel_error']:<15.2e}"
        )

    return x_test, scipy_result, results


def plot_convergence(x_test: np.ndarray, scipy_result: np.ndarray):
    """Plot convergence of JAX bessel_jn as n_iter increases."""
    print("\n" + "=" * 70)
    print("PLOTTING CONVERGENCE")
    print("=" * 70)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("JAX bessel_jn Convergence vs SciPy j0", fontsize=14, fontweight="bold")

    # Subsample for visualization
    plot_indices = np.linspace(0, len(x_test) - 1, 1000, dtype=int)
    x_plot = x_test[plot_indices]
    scipy_plot = scipy_result[plot_indices]

    # Plot 1: Function values for different n_iter
    ax = axes[0, 0]
    ax.plot(x_plot, scipy_plot, "k-", linewidth=2, label="SciPy j0 (ground truth)", alpha=0.8)

    colors = plt.colormaps["viridis"](np.linspace(0, 0.8, len(N_ITER_VALUES)))
    for n_iter, color in zip(N_ITER_VALUES[::2], colors[::2]):  # Plot every other
        jax_result = np.array(jax_j0(jnp.array(x_test), n_iter=n_iter))
        ax.plot(
            x_plot,
            jax_result[plot_indices],
            "--",
            alpha=0.7,
            label=f"JAX n_iter={n_iter}",
            color=color,
        )

    ax.set_xlabel("x")
    ax.set_ylabel("j0(x)")
    ax.set_title("Bessel Function Values")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim([0, 100])
    ax.grid(True, alpha=0.3)

    # Plot 2: Absolute error vs x for different n_iter
    ax = axes[0, 1]
    for n_iter, color in zip(N_ITER_VALUES[::2], colors[::2]):
        jax_result = np.array(jax_j0(jnp.array(x_test), n_iter=n_iter))
        abs_error = np.abs(scipy_result - jax_result)
        ax.semilogy(
            x_plot, abs_error[plot_indices], alpha=0.7, label=f"n_iter={n_iter}", color=color
        )

    ax.set_xlabel("x")
    ax.set_ylabel("Absolute Error |j0_scipy - j0_jax|")
    ax.set_title("Absolute Error vs Input Value")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim([0, 100])
    ax.grid(True, alpha=0.3)

    # Plot 3: Convergence of max error with n_iter
    ax = axes[1, 0]
    max_errors = []
    mean_errors = []

    for n_iter in N_ITER_VALUES:
        jax_result = np.array(jax_j0(jnp.array(x_test), n_iter=n_iter))
        errors = compute_relative_error(scipy_result, jax_result)
        max_errors.append(errors["max_rel_error"])
        mean_errors.append(errors["mean_rel_error"])

    ax.loglog(N_ITER_VALUES, max_errors, "bo-", label="Max Relative Error", markersize=8)
    ax.loglog(N_ITER_VALUES, mean_errors, "rs-", label="Mean Relative Error", markersize=8)
    ax.axhline(y=1e-15, color="k", linestyle="--", alpha=0.5, label="Machine epsilon (float64)")
    ax.axhline(y=1e-7, color="orange", linestyle="--", alpha=0.5, label="Typical float32")
    ax.set_xlabel("n_iter (JAX bessel_jn)")
    ax.set_ylabel("Relative Error")
    ax.set_title("Error Convergence vs Iteration Count")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, which="both")

    # Plot 4: Error distribution (histogram) for best n_iter
    ax = axes[1, 1]
    best_n_iter = 100
    jax_result = np.array(jax_j0(jnp.array(x_test), n_iter=best_n_iter))
    rel_errors = np.abs(scipy_result - jax_result) / (np.abs(scipy_result) + 1e-300)
    rel_errors = np.clip(rel_errors, 1e-20, 1)  # Clip for log scale

    ax.hist(np.log10(rel_errors), bins=50, alpha=0.7, edgecolor="black")
    ax.axvline(
        x=np.log10(np.mean(rel_errors)),
        color="r",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(rel_errors):.2e}",
    )
    ax.axvline(
        x=np.log10(np.median(rel_errors)),
        color="g",
        linestyle="--",
        linewidth=2,
        label=f"Median: {np.median(rel_errors):.2e}",
    )
    ax.set_xlabel("log10(Relative Error)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Error Distribution (n_iter={best_n_iter})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("bessel_convergence.png", dpi=150, bbox_inches="tight")
    print("Saved: bessel_convergence.png")
    plt.close()


# =============================================================================
# Performance Profiling
# =============================================================================


def profile_computation():
    """Profile compute time and memory for different implementations."""
    print("\n" + "=" * 70)
    print("PERFORMANCE PROFILING")
    print("=" * 70)

    # Test with different array sizes
    sizes = [100, 1000, 5000, 10000, 50000, 100000]
    n_repeats = 10

    results = {
        "sizes": sizes,
        "scipy": [],
        "numpy": [],
        "jax_cpu": [],
        "jax_gpu": [],
        "jax_jit": [],
    }

    print(f"\nArray sizes: {sizes}")
    print(f"Repeats per measurement: {n_repeats}\n")

    for size in sizes:
        print(f"Testing size={size}...")
        x_np = generate_test_values(X_MIN, X_MAX, size)
        x_jax = jnp.array(x_np)

        # Warm up JAX JIT
        _ = jax_j0_jit(x_jax, n_iter=50)
        jax.block_until_ready(_)

        # SciPy timing
        scipy_time = timeit.timeit(lambda: scipy_j0(x_np), number=n_repeats) / n_repeats
        results["scipy"].append(scipy_time)

        # NumPy (vectorized ufunc) timing
        numpy_time = timeit.timeit(
            lambda: np.array([scipy_j0(x) for x in x_np]), number=max(1, n_repeats // 10)
        ) / max(1, n_repeats // 10)
        results["numpy"].append(numpy_time)

        # JAX CPU (no JIT) timing
        with jax.default_device(jax.devices("cpu")[0]):
            jax_cpu_time = (
                timeit.timeit(
                    lambda: jax.block_until_ready(jax_j0(x_jax, n_iter=50)), number=n_repeats
                )
                / n_repeats
            )
            results["jax_cpu"].append(jax_cpu_time)

        # JAX JIT timing (first call compiles, subsequent are fast)
        # Time the JITted version (after warm-up)
        jax_jit_time = (
            timeit.timeit(
                lambda: jax.block_until_ready(jax_j0_jit(x_jax, n_iter=50)), number=n_repeats
            )
            / n_repeats
        )
        results["jax_jit"].append(jax_jit_time)

        # JAX GPU (if available)
        try:
            if len(jax.devices("gpu")) > 0:
                with jax.default_device(jax.devices("gpu")[0]):
                    x_gpu = jax.device_put(x_jax)
                    jax_gpu_time = (
                        timeit.timeit(
                            lambda: jax.block_until_ready(jax_j0_jit(x_gpu, n_iter=50)),
                            number=n_repeats,
                        )
                        / n_repeats
                    )
                    results["jax_gpu"].append(jax_gpu_time)
            else:
                results["jax_gpu"].append(None)
        except Exception:
            results["jax_gpu"].append(None)

    return results


def plot_performance(results: dict):
    """Plot performance comparison."""
    print("\n" + "=" * 70)
    print("PLOTTING PERFORMANCE")
    print("=" * 70)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Bessel Function Performance Comparison", fontsize=14, fontweight="bold")

    sizes = results["sizes"]

    # Plot 1: Execution time vs array size
    ax = axes[0]
    ax.loglog(sizes, results["scipy"], "bo-", label="SciPy j0", markersize=8, linewidth=2)
    ax.loglog(sizes, results["numpy"], "rs-", label="NumPy loop", markersize=8, linewidth=2)
    ax.loglog(sizes, results["jax_cpu"], "g^-", label="JAX CPU (no JIT)", markersize=8, linewidth=2)
    ax.loglog(sizes, results["jax_jit"], "mv-", label="JAX JIT", markersize=8, linewidth=2)

    if any(g is not None for g in results["jax_gpu"]):
        gpu_times = [g if g is not None else np.nan for g in results["jax_gpu"]]
        ax.loglog(sizes, gpu_times, "cD-", label="JAX GPU", markersize=8, linewidth=2)

    ax.set_xlabel("Array Size")
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Execution Time vs Array Size")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, which="both")

    # Plot 2: Speedup relative to SciPy
    ax = axes[1]
    speedup_jax_cpu = [s / j if j > 0 else 0 for s, j in zip(results["scipy"], results["jax_cpu"])]
    speedup_jax_jit = [s / j if j > 0 else 0 for s, j in zip(results["scipy"], results["jax_jit"])]

    ax.semilogx(sizes, speedup_jax_cpu, "g^-", label="JAX CPU speedup", markersize=8, linewidth=2)
    ax.semilogx(sizes, speedup_jax_jit, "mv-", label="JAX JIT speedup", markersize=8, linewidth=2)
    ax.axhline(y=1.0, color="k", linestyle="--", alpha=0.5, label="Baseline (SciPy)")

    if any(g is not None for g in results["jax_gpu"]):
        speedup_gpu = [
            s / g if g is not None and g > 0 else 0
            for s, g in zip(results["scipy"], results["jax_gpu"])
        ]
        ax.semilogx(sizes, speedup_gpu, "cD-", label="JAX GPU speedup", markersize=8, linewidth=2)

    ax.set_xlabel("Array Size")
    ax.set_ylabel("Speedup (relative to SciPy)")
    ax.set_title("Performance Speedup vs Array Size")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("bessel_performance.png", dpi=150, bbox_inches="tight")
    print("Saved: bessel_performance.png")
    plt.close()


def print_performance_table(results: dict):
    """Print performance results in a formatted table."""
    print("\n" + "=" * 70)
    print("PERFORMANCE RESULTS TABLE")
    print("=" * 70)

    print(
        f"\n{'Size':<10} {'SciPy (ms)':<12} {'JAX CPU (ms)':<14} {'JAX JIT (ms)':<14} {'Speedup':<10}"
    )
    print("-" * 70)

    for i, size in enumerate(results["sizes"]):
        scipy_ms = results["scipy"][i] * 1000
        jax_cpu_ms = results["jax_cpu"][i] * 1000
        jax_jit_ms = results["jax_jit"][i] * 1000
        speedup = scipy_ms / jax_jit_ms if jax_jit_ms > 0 else 0

        print(
            f"{size:<10} {scipy_ms:<12.3f} {jax_cpu_ms:<14.3f} {jax_jit_ms:<14.3f} {speedup:<10.2f}x"
        )


# =============================================================================
# Memory Profiling
# =============================================================================


def profile_memory():
    """Profile memory usage of different implementations."""
    print("\n" + "=" * 70)
    print("MEMORY PROFILING")
    print("=" * 70)

    import tracemalloc

    tracemalloc_available = True

    sizes = [1000, 10000, 50000, 100000]

    memory_results = {
        "sizes": sizes,
        "scipy_peak": [],
        "scipy_current": [],
        "jax_peak": [],
        "jax_current": [],
    }

    for size in sizes:
        print(f"\nTesting memory for size={size}...")
        x_np = generate_test_values(X_MIN, X_MAX, size)
        x_jax = jnp.array(x_np)

        # Warm up JAX
        _ = jax_j0_jit(x_jax, n_iter=50)
        jax.block_until_ready(_)

        if tracemalloc_available:
            # SciPy memory
            tracemalloc.start()
            _ = scipy_j0(x_np)
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            memory_results["scipy_current"].append(current / 1024 / 1024)  # MB
            memory_results["scipy_peak"].append(peak / 1024 / 1024)

            # JAX memory
            tracemalloc.start()
            _ = jax.block_until_ready(jax_j0_jit(x_jax, n_iter=50))
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            memory_results["jax_current"].append(current / 1024 / 1024)
            memory_results["jax_peak"].append(peak / 1024 / 1024)
        else:
            # Fallback: rough estimate
            memory_results["scipy_current"].append(x_np.nbytes / 1024 / 1024)
            memory_results["scipy_peak"].append(x_np.nbytes * 2 / 1024 / 1024)
            memory_results["jax_current"].append(x_jax.nbytes / 1024 / 1024)
            memory_results["jax_peak"].append(x_jax.nbytes * 2 / 1024 / 1024)

    # Print results
    print(f"\n{'Size':<10} {'SciPy Peak (MB)':<18} {'JAX Peak (MB)':<18} {'Ratio':<10}")
    print("-" * 60)
    for i, size in enumerate(sizes):
        ratio = (
            memory_results["jax_peak"][i] / memory_results["scipy_peak"][i]
            if memory_results["scipy_peak"][i] > 0
            else 0
        )
        print(
            f"{size:<10} {memory_results['scipy_peak'][i]:<18.3f} "
            f"{memory_results['jax_peak'][i]:<18.3f} {ratio:<10.2f}x"
        )

    return memory_results


# =============================================================================
# Edge Case Testing
# =============================================================================


def test_edge_cases():
    """Test edge cases and special values."""
    print("\n" + "=" * 70)
    print("EDGE CASE TESTING")
    print("=" * 70)

    edge_cases = {
        "zero": 0.0,
        "very_small": 1e-10,
        "small": 1e-5,
        "medium": 1.0,
        "large": 100.0,
        "very_large": 1000.0,
        "huge": 10000.0,
        "first_zero": 2.404825557695773,  # First zero of j0
        "second_zero": 5.520078110286311,  # Second zero of j0
    }

    print(f"\n{'Case':<15} {'x':<15} {'SciPy j0':<20} {'JAX j0':<20} {'Match?':<10}")
    print("-" * 90)

    for name, x in edge_cases.items():
        scipy_val = scipy_j0(x)
        jax_val = float(jax_j0(jnp.array([x]), n_iter=100)[0])

        # Check if they match within tolerance
        if np.isnan(scipy_val) and np.isnan(jax_val):
            match = "YES (both NaN)"
        elif np.isinf(scipy_val) and np.isinf(jax_val):
            match = "YES (both Inf)"
        elif abs(scipy_val) < 1e-300 and abs(jax_val) < 1e-300:
            match = "YES (both ~0)"
        else:
            rel_diff = abs(scipy_val - jax_val) / (abs(scipy_val) + 1e-300)
            match = "YES" if rel_diff < 1e-10 else f"NO ({rel_diff:.2e})"

        print(f"{name:<15} {x:<15.6e} {scipy_val:<20.12e} {jax_val:<20.12e} {match:<10}")

    # Test array behavior
    print("\n" + "-" * 90)
    print("Array behavior test:")
    test_array = np.array([0.0, 1e-10, 1.0, 10.0, 100.0])
    scipy_arr = scipy_j0(test_array)
    jax_arr = np.array(jax_j0(jnp.array(test_array), n_iter=100))

    print(f"Input:  {test_array}")
    print(f"SciPy:  {scipy_arr}")
    print(f"JAX:    {jax_arr}")
    print(f"Match:  {np.allclose(scipy_arr, jax_arr, rtol=1e-10, atol=1e-15)}")


# =============================================================================
# Main
# =============================================================================


def main():
    """Run all validation tests."""
    print("\n" + "=" * 70)
    print("JAX vs SciPy BESSEL FUNCTION VALIDATION SUITE")
    print("=" * 70)
    print(f"\nTest parameters matching your PSD pipeline:")
    print(f"  k_range: [{K_MIN}, {K_MAX}] ({NUM_K} points)")
    print(f"  r_max: {R_MAX}, dr: {DR}")
    print(f"  kr_matrix range: [{X_MIN:.2e}, {X_MAX:.2f}]")
    print(f"  JAX devices: {[str(d) for d in jax.devices()]}")

    # Run tests
    x_test, scipy_result, accuracy_results = validate_accuracy()
    plot_convergence(x_test, scipy_result)

    perf_results = profile_computation()
    plot_performance(perf_results)
    print_performance_table(perf_results)

    memory_results = profile_memory()
    test_edge_cases()

    # Final recommendations
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)

    # Find best n_iter for 1e-12 accuracy
    best_n_iter = None
    for n_iter in N_ITER_VALUES:
        if accuracy_results[n_iter]["max_rel_error"] < 1e-12:
            best_n_iter = n_iter
            break

    if best_n_iter:
        print(f"\n✓ For 1e-12 accuracy: use n_iter={best_n_iter}")
    else:
        print(f"\n✗ Cannot achieve 1e-12 accuracy with tested n_iter values")
        print(
            f"  Best max_rel_error: {min(r['max_rel_error'] for r in accuracy_results.values()):.2e}"
        )

    # Performance summary
    median_size_idx = len(perf_results["sizes"]) // 2
    median_size = perf_results["sizes"][median_size_idx]
    speedup = perf_results["scipy"][median_size_idx] / perf_results["jax_jit"][median_size_idx]

    print(f"\n✓ Performance: JAX JIT is {speedup:.1f}x faster than SciPy for size={median_size}")

    if speedup > 1.0:
        print(f"\n  RECOMMENDATION: Switch to JAX bessel_jn with n_iter={best_n_iter or 100}")
        print(
            f"  for significant speedup, IF {accuracy_results[best_n_iter or 100]['max_rel_error']:.2e}"
        )
        print(f"  accuracy is acceptable for your PSD calculations.")
    else:
        print(f"\n  RECOMMENDATION: Keep SciPy callback - no performance benefit from JAX")

    print("\n" + "=" * 70)
    print("Plots saved: bessel_convergence.png, bessel_performance.png")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
