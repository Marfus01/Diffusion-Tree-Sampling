#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:40:00
# rollback_diag.py for classes 1 and 3; ROOT (output directory) exported by the caller.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
for c in 1 3; do
  python -B rollback_diag.py $L2 --target $c --K ${K:-1000} --seed 0 --depths 1,2,5 --pcn-betas fwd --out "$ROOT"
done
