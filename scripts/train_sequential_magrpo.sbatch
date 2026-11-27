#!/bin/bash -l
#SBATCH --job-name=rsi-magrpo-cycle
#SBATCH --account=bgrd-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/magrpo-%j.out
#SBATCH --error=logs/magrpo-%j.err

set -euo pipefail
cd /projects/bgrd/xli63/rsi-math
module load python/miniforge3_pytorch/2.10.0
source /work/nvme/bgrd/xli63/rsi/rsi-venv/bin/activate
export HF_HOME=/work/nvme/bgrd/xli63/rsi/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
python scripts/train_sequential_magrpo.py train "$@"
