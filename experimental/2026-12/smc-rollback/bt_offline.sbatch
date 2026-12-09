#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
# bt_offline.py, one part per array task: line SLURM_ARRAY_TASK_ID + 1 of PARTS ('<class> <cells|events> <idx> <tag>');
# ROOT (output directory), TASK (task JSON) and PARTS exported by the caller.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD) task ${SLURM_ARRAY_TASK_ID}"
D=$HOME/run/dts
read -r C KIND IDX TAG < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$PARTS")
python -B bt_offline.py --model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt \
  --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg \
  --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin \
  --task "$TASK" --cls $C --kind $KIND --idx $IDX --tag $TAG \
  --budget-run $D/experiments/smc-rollback/20261207-timeprofile --smc-run $D/experiments/smc-rollback/20261207-timeprofile-smc \
  --out "$ROOT"
