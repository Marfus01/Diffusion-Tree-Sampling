#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:55:00
# Seeds 1 and 2 of the six resampling schemes (main chain only) for classes 1 and 3, then metrics_eval.py over
# these and the seed-0 endpoints in SEED0; ROOT and SEED0 exported by the caller.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
CLF="--tfg $D/third_party/Training-Free-Guidance --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
L2="--model cifar10 --ckpt $D/scratch/d1/models/openai_cifar10.pt --steps 50 $CLF"
for seed in 1 2; do
  for c in 1 3; do
    for rho in 0 0.8699; do
      for times in "" 40,30,20,10 45,40,35,30,25,20,15,10,5; do
        python -B schedule_diag.py $L2 --target $c --K 1000 --seed $seed ${times:+--times $times} --das-rho $rho --no-moves --out "$ROOT/ends"
      done
    done
  done
done
python -B metrics_eval.py --ends "$SEED0" "$ROOT/ends" --run $D/experiments/d1/S1-run/20261201-0109-full $CLF --out "$ROOT/metrics.json"
