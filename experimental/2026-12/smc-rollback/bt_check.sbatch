#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:40:00
# bt_check.py; ROOT (output directory) exported, CFGS (space-separated configs for the stream checks) optional.
set -uo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
python -B bt_check.py --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance \
  --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin --out "$ROOT" \
  ${CFGS:+--cfgs "$CFGS"}
