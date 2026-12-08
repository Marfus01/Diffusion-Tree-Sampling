#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:40:00
#SBATCH --array=0-1
# oan_offline.py, one class per array task (task a -> class (1, 3)[a]); ROOT (output directory) exported by the caller,
# EXTRA (further oan_offline.py arguments) optional.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
C=$([ "${SLURM_ARRAY_TASK_ID}" -eq 0 ] && echo 1 || echo 3)
python -B oan_offline.py $L2 --target $C --odenoise $D/experiments/smc-rollback/20261207-odenoise --out "$ROOT" ${EXTRA:-}
