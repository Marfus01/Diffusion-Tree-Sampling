#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH -t 4:00:00
# wave1_reresample.py over a wave-1 run; SRC, OUT exported by the caller, SRC_ALT (run dir with the ends missing
# from SRC) and UNITS (space-separated unit names, default all units of the configs) optional.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
python -B wave1_reresample.py --src "$SRC" ${SRC_ALT:+--src-alt "$SRC_ALT"} --out "$OUT" ${UNITS:+--units $UNITS} \
  --model cifar10 --tfg $D/third_party/Training-Free-Guidance \
  --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin
