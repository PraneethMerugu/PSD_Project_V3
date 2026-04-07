#!/bin/bash
# Parameter sweep for gamma=[1,3] and diffusion=[1,3] using multi_roi

echo "Starting multi-ROI parameter sweep..."
echo "===================================="

# Define parameter arrays
GAMMA_VALUES=(1.0 3.0)
D_VALUES=(1.0 3.0)

# Create output directory
mkdir -p sweep_results

# Sweep through all combinations
for gamma in "${GAMMA_VALUES[@]}"; do
    for D in "${D_VALUES[@]}"; do
        echo ""
        echo "Running: gamma=${gamma}, D=${D}"
        echo "----------------------------------------"
        
        # Run the multi_roi pipeline with current parameters
        python -m psd_tumor_pipeline.cli pipeline multi_roi \
            --gamma=${gamma} \
            --D=${D} \
            --t=1.0 \
            --n_rois=3 \
            --seed=42 \
            --grid_size=1024 \
            --resolution=0.5 \
            --rho_0_rate=7e-3 \
            --r_max=100.0 \
            --dr=1.0 \
            --smooth_window=3 \
            --k_min=0.0001 \
            --k_max=10.0 \
            --num_k=500 \
            --max_steps=1000 \
            --tol=1e-6 \
            --gamma_min=0.5 \
            --gamma_max=4.0 \
            --D_min=0.5 \
            --D_max=4.0 \
            2>&1 | tee "sweep_results/gamma${gamma}_D${D}.log"
        
        echo "Completed: gamma=${gamma}, D=${D}"
    done
done

echo ""
echo "===================================="
echo "Parameter sweep complete!"
echo "Results saved in sweep_results/"
echo ""
echo "Summary of runs:"
for gamma in "${GAMMA_VALUES[@]}"; do
    for D in "${D_VALUES[@]}"; do
        echo "  - gamma=${gamma}, D=${D}: sweep_results/gamma${gamma}_D${D}.log"
    done
done
