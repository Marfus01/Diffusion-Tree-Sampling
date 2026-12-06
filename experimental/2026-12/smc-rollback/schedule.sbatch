#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=01:00:00
# schedule_diag.py: six resampling schemes (adaptive / every 10 / every 5 steps, without and with DAS tempering)
# and the per-step statistics for classes 1 and 3, then schedule_eval.py; ROOT exported by the caller.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
RHO=0.8699
for c in 1 3; do
  python -B schedule_diag.py $L2 --target $c --K 1000 --seed 0 --stepwise --out "$ROOT"
  for rho in 0 $RHO; do
    for times in "" 40,30,20,10 45,40,35,30,25,20,15,10,5; do
      python -B schedule_diag.py $L2 --target $c --K 1000 --seed 0 ${times:+--times $times} --das-rho $rho --out "$ROOT"
    done
  done
done
python -B schedule_eval.py --dir "$ROOT" --run $D/experiments/d1/S1-run/20261201-0109-full --out "$ROOT/eval.json"
