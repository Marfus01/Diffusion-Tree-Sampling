#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH -x d1n41a12g03
# landscape.py for classes 1 and 3, then landscape_summary.py; ROOT (output directory) exported by the caller,
# EXTRA (further landscape.py arguments, e.g. a smaller --n-states) optional.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
POOL=$D/experiments/d1/S1-run/20261201-0109-full/l2/base_s201_shard0.pt
slot=0
for c in 1 3; do
  python -B landscape.py $L2 --target $c --class-slot $slot --pool $POOL --out "$ROOT" ${EXTRA:-}
  slot=$((slot + 1))
done
python -B landscape_summary.py --root "$ROOT"
