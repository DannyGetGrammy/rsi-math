#!/bin/bash -l
#SBATCH --job-name=rsi-math-pilot
#SBATCH --account=bgrd-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/math-pilot-%j.out
#SBATCH --error=logs/math-pilot-%j.err

set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"
module load python/miniforge3_pytorch/2.10.0
source /work/nvme/bgrd/xli63/rsi/rsi-venv/bin/activate
export HF_HOME=/work/nvme/bgrd/xli63/rsi/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONUNBUFFERED=1

output_dir="${1:-results/math_pilot}"
flock -n "$output_dir/generate.lock" \
    python scripts/math_pilot.py generate --output-dir "$output_dir"
python scripts/math_pilot.py score --output-dir "$output_dir"
