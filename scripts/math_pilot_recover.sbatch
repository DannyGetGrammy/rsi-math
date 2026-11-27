#!/bin/bash -l
#SBATCH --job-name=rsi-math-recover
#SBATCH --account=bgrd-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/math-recover-%j.out
#SBATCH --error=logs/math-recover-%j.err

set -euo pipefail
cd /projects/bgrd/xli63/rsi-math
module load python/miniforge3_pytorch/2.10.0
source /work/nvme/bgrd/xli63/rsi/rsi-venv/bin/activate
export HF_HOME=/work/nvme/bgrd/xli63/rsi/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONUNBUFFERED=1
python scripts/math_pilot_recover.py retry
python scripts/math_pilot_recover.py score
