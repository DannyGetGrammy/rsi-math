#!/bin/bash -l
#SBATCH --job-name=rsi-judge
#SBATCH --account=bgrd-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/rsi-judge-%j.out
#SBATCH --error=logs/rsi-judge-%j.err

set -euo pipefail
cd /projects/bgrd/xli63/rsi-math
module load python/miniforge3_pytorch/2.10.0
source /work/nvme/bgrd/xli63/rsi/rsi-venv/bin/activate
export HF_HOME=/work/nvme/bgrd/xli63/rsi/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
test "$#" -eq 2
python scripts/eval_judge_controlled.py evaluate --condition "$1" --pool-sha "$2"
