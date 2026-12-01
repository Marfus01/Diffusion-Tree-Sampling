#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
# One task of a plan.py phase; submitted by submit_chain.bash with ROOT and PHASE exported.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
if [ "$PHASE" = l2-gen2 ]; then python -B plan.py --root "$ROOT" --choose-classes l2; fi
python -B plan.py --root "$ROOT" --phase "$PHASE" --task "$SLURM_ARRAY_TASK_ID" > "$ROOT/logs/cmds-$PHASE-$SLURM_ARRAY_TASK_ID.txt"
while read -r cmd; do
  echo "+ $cmd"
  eval "$cmd" < /dev/null
done < "$ROOT/logs/cmds-$PHASE-$SLURM_ARRAY_TASK_ID.txt"
