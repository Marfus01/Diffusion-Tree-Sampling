#!/bin/bash
#SBATCH -J d1-probe
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:45:00
# Submit from this directory with -o <run dir>/slurm-%j.out and RUN=<run dir> exported.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
D=$HOME/run/dts
export HF_HOME=$D/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$D/scratch/.cache/torch
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
python -B probe_throughput.py --out "$RUN" --tfg $D/third_party/Training-Free-Guidance \
  --imagenet-ckpt $D/scratch/d1/models/openai_imagenet.pt \
  --cifar-clf $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin ${MODELS:+--models $MODELS}
