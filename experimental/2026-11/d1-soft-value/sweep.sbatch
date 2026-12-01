#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
# Pool-size sweep at level 2. STAGE=gen writes the held-out trajectories (steps 0-22 of 50);
# STAGE=eval runs pool_sweep.py for array task i: class 1 (i < 4) or 3, replicate i % 4 (3 = SIR pool).
# Exported by the caller: ROOT (this run), RUN (the S1-run root whose pools are reused).
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
M=$D/scratch/d1/models
L2="--model cifar10 --ckpt $M/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
# abar of sampling steps 0, 3, 6, 9, 12, 14, 16, 19, 22
BANDS=0.0000404,0.000133,0.000409,0.00116,0.00311,0.00562,0.00999,0.0221,0.0457
P=$RUN/l2
if [ "$STAGE" = gen ]; then
  for k in 0 1 2 3; do
    python -B generate.py --mode traj $L2 --n 2048 --batch 512 --grad-batch 256 --band-abar $BANDS --seed 302 --shard $k --out "$ROOT"
  done
  exit 0
fi
TRAJ="$ROOT/traj_s302_shard0.pt $ROOT/traj_s302_shard1.pt $ROOT/traj_s302_shard2.pt $ROOT/traj_s302_shard3.pt"
i=$SLURM_ARRAY_TASK_ID
c=$(( i < 4 ? 1 : 3 ))
r=$(( i % 4 ))
if [ $r -lt 3 ]; then
  POOL="--base $P/base_s$((101 + r))_shard0.pt --tilt $P/lidar_c${c}_s$((401 + r))_shard0.pt"
  name=c${c}_lidar_r$r
else
  POOL="--base $P/base_s101_shard0.pt --tilt-sir $(echo $P/base_s201_shard{0..4}.pt) --n-tilt 10000"
  name=c${c}_sir
fi
python -B pool_sweep.py --traj $TRAJ $POOL --target $c --out "$ROOT/sweep_$name.pt"
