#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH -x d1n41a12g03
# genealogy_weights.py on a genealogy.py run, then genealogy_weights_summary.py; ROOT (output directory) and PREV (the
# genealogy.py run directory, with its genealogy_ext.py files) exported by the caller, EXTRA optional
# (e.g. --classes 3 --seeds 0 for the smoke run).
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
python -B genealogy_weights.py $L2 --prev "$PREV" --out "$ROOT" ${EXTRA:-}
python -B genealogy_weights_summary.py --root "$ROOT"
