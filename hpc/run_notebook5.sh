#!/bin/bash
#SBATCH --account=3213027
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=fi2010_fwd5
#SBATCH --time=12:00:00
#SBATCH --output=logs/notebook5_%j.out
#SBATCH --error=logs/notebook5_%j.err
# Run from the project folder:  mkdir -p logs && sbatch hpc/run_notebook5.sh
# Needs results/ from notebook 2, data/mid_prices.npz, code/forward_matched_labels.py; uses results_forward/ (notebook 4)
# and visual_analysis/temporal_masking_all.csv (notebook 3) for the masking comparison: run notebooks 3 and 4 first.
# Trains the corrected matched-label models into results_forward_matched_corrected/; resubmit to continue after a stop.
# Grid: FI2010_GRID=full (12 experiments, 180 runs, ~1.5 h GPU) or FI2010_GRID=slim (representation A, 45 runs, ~25 min).
set -eo pipefail          # no -u: "module load" and "conda activate" use unset variables
module load miniconda3
eval "$(conda shell.bash hook)"
conda activate deeplob
export PYTHONNOUSERSITE=1
export FI2010_GRID=${FI2010_GRID:-full}

cd "$SLURM_SUBMIT_DIR"
python -c "import nbconvert, ipykernel, sklearn, pandas, matplotlib" 2>/dev/null || \
    pip install --quiet nbconvert ipykernel scikit-learn pandas matplotlib
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
jupyter nbconvert --to notebook --execute 5_FI2010_forward_labels_matched.ipynb \
    --output 5_FI2010_forward_labels_matched_executed.ipynb --ExecutePreprocessor.timeout=-1
