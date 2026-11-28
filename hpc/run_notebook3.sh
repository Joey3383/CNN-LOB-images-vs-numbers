#!/bin/bash
#SBATCH --account=3213027
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=fi2010_visual3
#SBATCH --time=03:00:00
#SBATCH --output=logs/notebook3_%j.out
#SBATCH --error=logs/notebook3_%j.err
# Run from the project folder AFTER notebook 2:  mkdir -p logs && sbatch hpc/run_notebook3.sh
# Needs results/checkpoints/, results/predictions/ and the per-run JSON files of notebook 2.
# Writes all figures and tables to visual_analysis/ (COMPLETE.json at the end).
set -eo pipefail          # no -u: "module load" and "conda activate" use unset variables
module load miniconda3
eval "$(conda shell.bash hook)"
conda activate deeplob
export PYTHONNOUSERSITE=1
cd "$SLURM_SUBMIT_DIR"
python -c "import nbconvert, ipykernel, sklearn, pandas, matplotlib" 2>/dev/null || \
    pip install --quiet nbconvert ipykernel scikit-learn pandas matplotlib
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
jupyter nbconvert --to notebook --execute 3_FI2010_visual_analysis.ipynb \
    --output 3_FI2010_visual_analysis_executed.ipynb --ExecutePreprocessor.timeout=-1
