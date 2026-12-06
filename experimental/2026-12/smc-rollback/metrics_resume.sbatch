#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:50:00
# The four seed-0 class-3 endpoints that metrics.sbatch did not reach (metrics_eval.py --runs-only), then
# metrics_real.py over all 36 endpoints; ROOT and SEED0 exported by the caller.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
CLF="--tfg $D/third_party/Training-Free-Guidance --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
python -B metrics_eval.py --ends "$SEED0" --run $D/experiments/d1/S1-run/20261201-0109-full $CLF --runs-only \
  --only end_c3_fix40-30-20-10_das.pt end_c3_fix40-30-20-10_plain.pt end_c3_fix45-40-35-30-25-20-15-10-5_das.pt end_c3_fix45-40-35-30-25-20-15-10-5_plain.pt \
  --out "$ROOT/metrics_rest.json"
python -B metrics_real.py --ends "$SEED0" "$ROOT/ends" --data-path $D/data/torchvision $CLF --out "$ROOT/metrics_real.json"
