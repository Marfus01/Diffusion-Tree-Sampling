#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:30:00
# metrics_real.py over the seed-0 endpoints in SEED0 and the seed-1, 2 endpoints in ROOT/ends; ROOT, SEED0 exported.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
python -B metrics_real.py --ends "$SEED0" "$ROOT/ends" --data-path $D/data/torchvision --tfg $D/third_party/Training-Free-Guidance \
  --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin --out "$ROOT/metrics_real.json"
