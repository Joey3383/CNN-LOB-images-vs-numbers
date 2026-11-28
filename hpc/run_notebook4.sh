#!/bin/bash
#SBATCH --account=3213027
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=fi2010_robust
#SBATCH --time=12:00:00
#SBATCH --output=logs/notebook4_%j.out
#SBATCH --error=logs/notebook4_%j.err
# Run from the project folder:  mkdir -p logs && sbatch hpc/run_notebook4.sh
# Needs results/ from notebook 2 (for the bootstrap of the original results) and data/labels_forward.npz.
# Trains the 180 forward-label models into results_forward/; if the job stops, submit it again to continue.

module load miniconda3
eval "$(conda shell.bash hook)"
conda activate deeplob
export PYTHONNOUSERSITE=1

cd "$SLURM_SUBMIT_DIR"
python -c "import nbconvert, ipykernel, sklearn, pandas, matplotlib" 2>/dev/null || \
    pip install --quiet nbconvert ipykernel scikit-learn pandas matplotlib
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
jupyter nbconvert --to notebook --execute 4_FI2010_robustness.ipynb \
    --output 4_FI2010_robustness_executed.ipynb --ExecutePreprocessor.timeout=-1
