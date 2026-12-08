#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=01:30:00
# mgps_offline.py for classes 1 and 3 in one job (class 3 reuses class 1's c_vjp); ROOT (output directory) and HALF (oan_offline run) exported.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
python -B mgps_offline.py $L2 --target 1 --odenoise $D/experiments/smc-rollback/20261207-odenoise --half "$HALF" --out "$ROOT"
CV=$(python -c "import json; print(json.load(open('$ROOT/mgps_offline_c1.json'))['c_vjp'])")
python -B mgps_offline.py $L2 --target 3 --odenoise $D/experiments/smc-rollback/20261207-odenoise --half "$HALF" --out "$ROOT" --cvjp $CV
