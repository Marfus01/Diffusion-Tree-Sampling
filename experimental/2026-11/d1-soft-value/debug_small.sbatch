#!/bin/bash
#SBATCH -J d1-debug
#SBATCH -p hp_a800,gpu_a800
#SBATCH --gpus=1
#SBATCH --time=00:45:00
# Every stage of levels 2 and 3 at toy sizes. Submit from this directory with RUN=<run dir> exported
# and -o $RUN/slurm-%j.out.
set -euo pipefail
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate d1
D=$HOME/run/dts
export HF_HOME=$D/scratch/.cache/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$D/scratch/.cache/torch
TFG=$D/third_party/Training-Free-Guidance
M=$D/scratch/d1/models
C="--model cifar10 --ckpt $M/openai_cifar10.pt --tfg $TFG --steps 50 --clf-kind tfg_resnet --clf-path $M/resnet_cifar10.pt"
I="--model imagenet256 --ckpt $M/openai_imagenet.pt --tfg $TFG --steps 100 --clf-kind google/vit-base-patch16-224"
P=$RUN/cifar
set -x
python -B debug_checks.py --model cifar10 --ckpt $M/openai_cifar10.pt --tfg $TFG --steps 50
python -B generate.py --mode base $C --n 512 --batch 256 --seed 1 --out $P
python -B generate.py --mode base $C --n 256 --batch 256 --seed 2 --out $P
python -B generate.py --mode lidar $C --n 256 --batch 128 --seed 1 --target 3 --base-pool $P/base_s1_shard0.pt --out $P
python -B generate.py --mode lidar $C --n 256 --batch 128 --seed 2 --target 3 --base-pool $P/base_s1_shard0.pt --out $P
python -B generate.py --mode traj $C --n 64 --batch 64 --grad-batch 32 --seed 3 --out $P
python -B eval_offline.py $C --traj $P/traj_s3_shard0.pt --base $P/base_s1_shard0.pt --tilt $P/lidar_c3_s1_shard0.pt \
  --heldout-base $P/base_s2_shard0.pt --heldout-tilt $P/lidar_c3_s2_shard0.pt --target 3 --batch 32 --grad-batch 16 \
  --n-boot 8 --out $P/eval_c3_lidar.pt
python -B eval_offline.py $C --traj $P/traj_s3_shard0.pt --base $P/base_s1_shard0.pt --tilt-sir $P/base_s2_shard0.pt \
  --n-tilt 256 --target 3 --parts pools,beta --batch 32 --out $P/eval_c3_sir.pt
python -B analyze.py --eval $P/eval_c3_lidar.pt $P/eval_c3_sir.pt --base $P/base_s1_shard0.pt --out $P/analysis
for cfg in zero lidar bar_mixture weighted_average plug_in; do
  python -B downstream.py sample $C --config $cfg --base $P/base_s1_shard0.pt --tilt $P/lidar_c3_s1_shard0.pt \
    --target 3 --n 64 --batch 64 --grad-batch 32 --out $P/samples
done
python -B downstream.py eval --samples $P/samples/*.pt --data-path $D/data/torchvision --lpips-pairs 200 --out $P/downstream.json
Q=$RUN/imagenet
python -B debug_checks.py --model imagenet256 --ckpt $M/openai_imagenet.pt --tfg $TFG --steps 100 --batch 2
python -B generate.py --mode base $I --n 16 --batch 16 --seed 1 --out $Q
python -B generate.py --mode lidar $I --n 8 --batch 8 --seed 1 --target 111 --base-pool $Q/base_s1_shard0.pt --out $Q
python -B generate.py --mode traj $I --n 4 --batch 4 --grad-batch 2 --seed 3 --out $Q
python -B eval_offline.py $I --traj $Q/traj_s3_shard0.pt --base $Q/base_s1_shard0.pt --target 111 \
  --parts beta,boot,plugin,mc --batch 4 --grad-batch 2 --n-boot 4 --out $Q/eval_c111_base.pt
python -B eval_offline.py $I --traj $Q/traj_s3_shard0.pt --base $Q/base_s1_shard0.pt --tilt $Q/lidar_c111_s1_shard0.pt \
  --target 111 --parts pools,beta,plugin --batch 4 --grad-batch 2 --out $Q/eval_c111_lidar.pt
python -B analyze.py --eval $Q/eval_c111_base.pt $Q/eval_c111_lidar.pt --base $Q/base_s1_shard0.pt --out $Q/analysis
