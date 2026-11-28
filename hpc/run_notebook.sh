#!/bin/bash
#SBATCH --account=3213027
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=fi2010_img_vs_num
#SBATCH --time=12:00:00
#SBATCH --output=logs/notebook_%j.out
#SBATCH --error=logs/notebook_%j.err
# Run from the project folder:  mkdir -p logs && sbatch hpc/run_notebook.sh
# Executes notebook 2 (QUICK = False) and saves a copy with all outputs.
# Finished runs are in results/; if the job stops, submit it again and it continues where it stopped.

module load miniconda3
eval "$(conda shell.bash hook)"
conda activate deeplob
export PYTHONNOUSERSITE=1

cd "$SLURM_SUBMIT_DIR"
python -c "import nbconvert, ipykernel, sklearn, pandas, matplotlib" 2>/dev/null || \
    pip install --quiet nbconvert ipykernel scikit-learn pandas matplotlib
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
jupyter nbconvert --to notebook --execute 2_FI2010_images_vs_numbers.ipynb \
    --output 2_FI2010_images_vs_numbers_executed.ipynb --ExecutePreprocessor.timeout=-1
