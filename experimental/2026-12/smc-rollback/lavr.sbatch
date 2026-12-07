#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
# Worker of the lookahead 降方差 queue (lavr_run.py); ROOT exported by the caller, PLAN (unit-plan module), ONLY
# (all | smoke) and STOP (hours after which no new unit is taken) optional. Submitted as an array, one worker per task.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD) task ${SLURM_ARRAY_TASK_ID:-}"
D=$HOME/run/dts
python -B lavr_run.py --root "$ROOT" --plan "${PLAN:-lavr_plan}" --only "${ONLY:-all}" --stop-after "${STOP:-9.5}" \
  --model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 \
  --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin \
  --data-path $D/data/torchvision --pool-run $D/experiments/d1/S1-run/20261201-0109-full
