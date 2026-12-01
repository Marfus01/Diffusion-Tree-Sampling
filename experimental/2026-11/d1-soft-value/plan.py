"""Task lists of the level-2 and level-3 runs (EXPERIMENT_PLAN 块 2–7); one GPU task per array index.

  python plan.py --root <run root> --phase <phase> --count          number of array tasks
  python plan.py --root <run root> --phase <phase> --task <k>       shell commands of task k
  python plan.py --root <run root> --choose-classes l2|l3           writes classes.json from the base pools

Phases, in order (each depends on the previous ones):
  l2-gen1   base pools (3 replicates x 1e4), extra base for the resampled tilt pool (5e4), 8192 trajectories
  l2-gen2   LiDAR-guided tilt pools, 2 classes x 3 replicates x 1e4          (after --choose-classes l2)
  l2-eval   offline evaluation, 2 classes x (3 replicates + resampled tilt pool); then analyze.py
  l2-down   block 7 samples, 5 configurations x 2 classes x 2560
  l2-down-eval  their downstream metrics
  l3-gen1   ImageNet base pool 4096 and 1024 trajectories
  l3-eval1  A–b, ESS and beta terms per class for the 6 classes                  (after --choose-classes l3)
  l3-gen2   LiDAR-guided tilt pools, 2 classes x 2048          (only if l2 passes and some band has ESS > 1)
  l3-eval2  pool estimators and plug-in on the 2 classes
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = '$HOME/run/dts'
M = f'{D}/scratch/d1/models'
TFG = f'{D}/third_party/Training-Free-Guidance'
L2 = (f'--model cifar10 --ckpt {M}/openai_cifar10.pt --tfg {TFG} --steps 50 '
      f'--clf-kind edadaltocg --clf-path {D}/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin')
L3 = (f'--model imagenet256 --ckpt {M}/openai_imagenet.pt --tfg {TFG} --steps 100 '
      f'--clf-kind google/vit-base-patch16-224 --preprocess unit')
# level 3: at d = 196608 the kernel logits spread like sqrt(abar) |z| (about 17 at abar = 0.005), so the
# bands reach down to the first steps, where the base-kernel ESS can exceed 1
BANDS2, BANDS3 = '0.01,0.02,0.05,0.1,0.2,0.5', '0.0001,0.0005,0.002,0.01,0.05'
L3_CLASSES = [111, 130, 207, 222, 333, 444]
REPS = [0, 1, 2]
BASE_SEED, SIR_SEED, TRAJ_SEED = 101, 201, 301
N2, N_SIR_SHARDS, T2_SHARDS = 10_000, 5, 4
N3_SHARDS = 8


def py(script, args):
    return f'python -B {script} {args}'


def base2(r):
    return f'{{root}}/l2/base_s{BASE_SEED + r}_shard0.pt'


def lidar2(c, r):
    return f'{{root}}/l2/lidar_c{c}_s{BASE_SEED + r}_shard0.pt'


def traj2():
    return ' '.join(f'{{root}}/l2/traj_s{TRAJ_SEED}_shard{k}.pt' for k in range(T2_SHARDS))


def classes(root, level):
    return json.loads((Path(root) / f'classes_{level}.json').read_text())['classes']


def tasks(root, phase):
    out = f'{root}/l2' if phase.startswith('l2') else f'{root}/l3'
    if phase == 'l2-gen1':
        cmds = [py('generate.py', f'--mode base {L2} --n {N2} --batch 1000 --seed {BASE_SEED + r} --out {out}') for r in REPS]
        cmds += [py('generate.py', f'--mode base {L2} --n {N2} --batch 1000 --seed {SIR_SEED} --shard {k} --out {out}')
                 for k in range(N_SIR_SHARDS)]
        cmds += [py('generate.py', f'--mode traj {L2} --n 2048 --batch 512 --grad-batch 256 --band-abar {BANDS2} --seed {TRAJ_SEED} --shard {k} --out {out}')
                 for k in range(T2_SHARDS)]
        return [cmds[k::4] for k in range(4)]                       # 12 commands on 4 GPUs
    if phase == 'l2-gen2':
        return [[py('generate.py', f'--mode lidar {L2} --n {N2} --batch 1000 --seed {BASE_SEED + r} --target {c} '
                    f'--base-pool {base2(r)} --out {out}').format(root=root)] for c in classes(root, 'l2') for r in REPS]
    if phase == 'l2-eval':
        sir = ' '.join(f'{out}/base_s{SIR_SEED}_shard{k}.pt' for k in range(N_SIR_SHARDS))
        res = []
        for c in classes(root, 'l2'):
            for r in REPS:
                h = (r + 1) % 3                                     # held-out pools for the diagnostic
                parts = 'pools,beta,boot,alpha,diag,plugin,mc,bellman' if r == 0 else 'pools,beta,boot,alpha,diag,bellman'
                res.append([py('eval_offline.py', f'{L2} --traj {traj2()} --base {base2(r)} --tilt {lidar2(c, r)} '
                               f'--heldout-base {base2(h)} --heldout-tilt {lidar2(c, h)} --target {c} --parts {parts} '
                               f'--batch 256 --grad-batch 64 --out {out}/eval_c{c}_lidar_r{r}.pt')])
            res.append([py('eval_offline.py', f'{L2} --traj {traj2()} --base {base2(0)} --tilt-sir {sir} --n-tilt {N2} '
                           f'--target {c} --parts pools,beta,boot,alpha,bellman --batch 256 --grad-batch 64 '
                           f'--out {out}/eval_c{c}_sir.pt')])
        return [[c.format(root=root) for c in t] for t in res]
    if phase == 'l2-down':
        res = [[py('downstream.py', f'sample {L2} --config {cfg} --base {base2(0)} --tilt {lidar2(c, 0)} --target {c} '
                   f'--n 2560 --batch 512 --grad-batch 256 --out {out}/samples')]
               for c in classes(root, 'l2') for cfg in ('zero', 'lidar', 'bar_mixture', 'weighted_average', 'plug_in')]
        return [[c.format(root=root) for c in t] for t in res]
    if phase == 'l2-down-eval':
        return [[py('downstream.py', f'eval --samples {out}/samples/*.pt --data-path {D}/data/torchvision '
                    f'--out {out}/downstream.json')]]
    if phase == 'l3-gen1':
        return [[py('generate.py', f'--mode base {L3} --n 512 --batch 64 --seed {BASE_SEED} --shard {k} --out {out}'),
                 py('generate.py', f'--mode traj {L3} --n 128 --batch 64 --grad-batch 8 --band-abar {BANDS3} --half-traj --seed {TRAJ_SEED} --shard {k} --out {out}')]
                for k in range(N3_SHARDS)]
    base3 = ' '.join(f'{out}/base_s{BASE_SEED}_shard{k}.pt' for k in range(N3_SHARDS))
    traj3 = ' '.join(f'{out}/traj_s{TRAJ_SEED}_shard{k}.pt' for k in range(N3_SHARDS))
    if phase == 'l3-eval1':
        return [[py('eval_offline.py', f'{L3} --traj {traj3} --base {base3} --target {c} --parts beta,boot '
                    f'--batch 64 --grad-batch 8 --out {out}/eval_c{c}_base.pt') for c in L3_CLASSES]]
    if phase == 'l3-gen2':
        return [[py('generate.py', f'--mode lidar {L3} --n 512 --batch 64 --seed {BASE_SEED} --shard {k} --target {c} '
                    f'--base-pool {base3} --out {out}')] for c in classes(root, 'l3') for k in range(4)]
    if phase == 'l3-eval2':
        return [[py('eval_offline.py', f'{L3} --traj {traj3} --base {base3} --tilt '
                    + ' '.join(f'{out}/lidar_c{c}_s{BASE_SEED}_shard{k}.pt' for k in range(4))
                    + f' --target {c} --parts pools,beta,plugin --batch 64 --grad-batch 8 --out {out}/eval_c{c}_lidar.pt')]
                for c in classes(root, 'l3')]
    raise ValueError(phase)


def choose_classes(root, level):
    """The most and the least sparse class by 1 + chi^2 = E[R^2] / E[R]^2 on the base pool(s)."""
    import torch
    sub = Path(root) / level
    paths = sorted(sub.glob(f'base_s{BASE_SEED}*.pt'))
    lp = torch.cat([torch.load(p, map_location='cpu')['logp'] for p in paths]).double()
    r = torch.exp(lp)
    chi = (r * r).mean(0) / r.mean(0) ** 2
    cand = list(range(lp.shape[1])) if level == 'l2' else L3_CLASSES
    ranked = sorted(cand, key=lambda c: float(chi[c]))
    res = {'classes': [ranked[-1], ranked[0]], 'chi2_plus_1': {c: float(chi[c]) for c in cand}}
    (Path(root) / f'classes_{level}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--phase')
    ap.add_argument('--task', type=int)
    ap.add_argument('--count', action='store_true')
    ap.add_argument('--choose-classes', choices=['l2', 'l3'])
    args = ap.parse_args()
    if args.choose_classes:
        return choose_classes(args.root, args.choose_classes)
    ts = tasks(args.root, args.phase)
    if args.count:
        print(len(ts))
    else:
        print('\n'.join(ts[args.task]))


if __name__ == '__main__':
    main()
