#!/bin/bash
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
# transfer_check.py for array task i: class 1 (i < 3) or 3, replicate r = i % 3, on the level-2 held-out
# trajectories of RUN with the pools of the e2e run PREV. Exported by the caller: ROOT, RUN, PREV,
# optionally MAX_TRAJ (debug).
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=$HOME/run/dts/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$HOME/run/dts/scratch/.cache/torch
echo "$(hostname) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader) commit $(git rev-parse HEAD)"
D=$HOME/run/dts
M=$D/scratch/d1/models
L2="--model cifar10 --ckpt $M/openai_cifar10.pt --tfg $D/third_party/Training-Free-Guidance --steps 50 --clf-kind edadaltocg --clf-path $D/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin"
i=$SLURM_ARRAY_TASK_ID
c=$(( i < 3 ? 1 : 3 ))
r=$(( i % 3 ))
TRAJ=$(echo $RUN/l2/traj_s301_shard{0..3}.pt)
python -B transfer_check.py $L2 --traj $TRAJ --base $RUN/l2/base_s$((101 + r))_shard0.pt \
  --tilt "$PREV/tilt/lidar_c${c}_s$((401 + r))_shard{n}.pt" --pool-seed $((500 + r)) --target $c \
  ${MAX_TRAJ:+--max-traj $MAX_TRAJ} --out "$ROOT/transfer_c${c}_r$r.pt"
