#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
# One array task of an e2e_plan.py stage (or of PLAN, e.g. e2e_scale_plan.py with PREV).
# Exported by the caller: ROOT, RUN, STAGE, optionally PLAN, PREV and D1_SMALL.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
mkdir -p "$ROOT/logs"
python -B "${PLAN:-e2e_plan.py}" --root "$ROOT" --run "$RUN" ${PREV:+--prev "$PREV"} --stage "$STAGE" --task "$SLURM_ARRAY_TASK_ID" > "$ROOT/logs/cmds-$STAGE-$SLURM_ARRAY_TASK_ID.txt"
while read -r cmd; do
  echo "+ $cmd"
  eval "$cmd" < /dev/null
done < "$ROOT/logs/cmds-$STAGE-$SLURM_ARRAY_TASK_ID.txt"
