#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH -x d1n41a12g03
# gradient.py for classes 1 and 3 at the units of the landscape run SRC, then gradient_summary.py; ROOT (output
# directory) and SRC exported by the caller, EXTRA (further gradient.py arguments, e.g. --n-eval 16) optional.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
L2DIR=$D/experiments/d1/S1-run/20261201-0109-full/l2
slot=0
for c in 1 3; do
  python -B gradient.py $L2 --target $c --class-slot $slot --src "$SRC" --pool $L2DIR/base_s201_shard0.pt \
    --tilt $L2DIR/lidar_c${c}_s401_shard0.pt --out "$ROOT" ${EXTRA:-}
  slot=$((slot + 1))
done
python -B gradient_summary.py --root "$ROOT"
