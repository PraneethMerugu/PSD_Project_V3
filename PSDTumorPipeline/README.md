# PSD Tumor Pipeline

A protocol-driven, JAX-based pipeline for estimating tumor growth and invasion parameters from spatial point patterns via Power Spectral Density (PSD) analysis.

This is a complete refactor of the original `psd_analysis` package, bringing:
- **Equinox typed protocols** for all pipeline stages.
- **Python Fire CLI** for modular execution.
- **Strict separation of concerns**.
