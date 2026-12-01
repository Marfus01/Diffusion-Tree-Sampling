#!/bin/bash
#SBATCH -J d1-phase
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
# One task of a plan.py phase. Submit from this directory as
#   n=$(python plan.py --root $ROOT --phase $PHASE --count)
#   sbatch --array=0-$((n-1)) --time=<limit> --export=ALL,ROOT=$ROOT,PHASE=$PHASE -J d1-$PHASE \
#          -o $ROOT/logs/%x-%A_%a.out run_phase.sbatch
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
python -B plan.py --root "$ROOT" --phase "$PHASE" --task "$SLURM_ARRAY_TASK_ID" | while read -r cmd; do
  echo "+ $cmd"
  eval "$cmd" < /dev/null
done
