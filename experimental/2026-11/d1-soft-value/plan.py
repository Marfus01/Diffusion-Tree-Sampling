"""Task lists of the level-2 and level-3 runs (EXPERIMENT_PLAN 块 2–7); one GPU task per array index.

  python plan.py --root <run root> --phase <phase> --count          number of array tasks
  python plan.py --root <run root> --phase <phase> --task <k>       shell commands of task k
  python plan.py --root <run root> --choose-classes l2|l3           writes classes_<level>.json

D1_SMALL=1 shrinks every size (same task structure) for a rehearsal of the whole chain; D1_FORCE_GATE=1
opens the level-3 gate regardless of the results (rehearsal only).

Phases and their dependencies (submit_chain.bash submits all of them at once with afterok):
  l2-gen1       base pools (3 replicates), extra base for the resampled tilt pool, trajectories
  l2-gen2       LiDAR-guided tilt pools, 2 classes x 3 replicates       (classes chosen at its start)
  l2-eval       offline evaluation, 2 classes x (3 replicates + resampled tilt pool)
  l2-analyze    analyze.py over l2-eval; writes l2/analysis/
  l2-down       block 7 samples, 6 configurations x 2 classes            (after l2-analyze; no-ops unless l2 passes)
  l2-down-eval  their downstream metrics
  l3-gen1       ImageNet base pool and trajectories
  l3-eval1      A–b, ESS and beta terms for the 6 classes; chooses the 2 classes; analyze.py
  l3-gen2       LiDAR-guided tilt pools, 2 classes                       (after l2-analyze and l3-eval1;
  l3-eval2      pool estimators and plug-in on the 2 classes              no-ops unless gate_l3 is open)
  l3-analyze2   analyze.py over l3-eval2
"""
import argparse
import json
import os
from pathlib import Path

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
BASE_SEED, SIR_SEED, TRAJ_SEED, TILT_SEED = 101, 201, 301, 401     # distinct seeds: independent random streams
N_SIR_SHARDS, T2_SHARDS, N3_SHARDS, N3_TILT_SHARDS = 5, 4, 8, 4
SMALL = os.environ.get('D1_SMALL') == '1'
S = dict(n2=256, traj2=32, down=64, base3=4, traj3=2, tilt3=4, b3=4, g3=2, boot=4, lpips=200) if SMALL else \
    dict(n2=10_000, traj2=2048, down=2560, base3=512, traj3=128, tilt3=512, b3=64, g3=8, boot=32, lpips=2000)
DOWN_CONFIGS = ('zero', 'lidar', 'concatenated', 'bar_mixture', 'weighted_average', 'plug_in')
COUNTS = {'l2-gen1': 4, 'l2-gen2': 6, 'l2-eval': 8, 'l2-analyze': 1, 'l2-down': 6, 'l2-down-eval': 1,
          'l3-gen1': N3_SHARDS, 'l3-eval1': 1, 'l3-gen2': 2 * N3_TILT_SHARDS, 'l3-eval2': 2, 'l3-analyze2': 1}
# gates fixed before the run (EXPERIMENT_PLAN 运行顺序 第 4、6、7 条): level 2 passes when all three main
# gates pass in every LiDAR replicate of both classes; blocks 7 and the second level-3 step run only
# then, and the latter also needs a level-3 main band (calibration-split base-kernel ESS >= analyze.ESS_MIN).
L2_MAIN_GATES = ['bar_mixture - lidar', 'bar_mixture - concatenated', 'bar_mixture - weighted_average']


def py(script, args):
    return f'python -B {script} {args}'


def classes(root, level):
    return json.loads((Path(root) / f'classes_{level}.json').read_text())['classes']


def gate_l2(root):
    """(passes, per-replicate verdicts) of level 2."""
    a2 = json.loads((Path(root) / 'l2/analysis/analysis.json').read_text())
    verdicts = {f'c{c}_r{r}': {g: a2.get(f'eval_c{c}_lidar_r{r}', {}).get('gates', {}).get(g, {}).get('verdict')
                               for g in L2_MAIN_GATES} for c in classes(root, 'l2') for r in REPS}
    return all(v == 'pass' for d in verdicts.values() for v in d.values()), verdicts


def gate_l3(root):
    """(open, reasons) for the second level-3 step; written to gate_l3.json."""
    ok2, verdicts = gate_l2(root)
    reasons = {'l2_verdicts': verdicts}
    a3 = json.loads((Path(root) / 'l3/analysis1/analysis.json').read_text())
    first = next(v for k, v in a3.items() if k.startswith('eval_c'))
    reasons['l3_main_bands'] = first['main_bands']
    reasons['l3_ess_median_by_abar'] = {b['abar']: b.get('ess_lidar_median') for b in first['bands']}
    ok3 = len(first['main_bands']) > 0
    forced = os.environ.get('D1_FORCE_GATE') == '1'          # rehearsal only: exercise the open path
    res = {'open': bool((ok2 and ok3) or forced), 'forced': forced, 'l2_passes': bool(ok2), 'l3_ess_ok': bool(ok3), **reasons}
    (Path(root) / 'gate_l3.json').write_text(json.dumps(res, indent=1))
    return res['open']


def tasks(root, phase):
    l2, l3 = f'{root}/l2', f'{root}/l3'
    base2 = lambda r: f'{l2}/base_s{BASE_SEED + r}_shard0.pt'
    lidar2 = lambda c, r: f'{l2}/lidar_c{c}_s{TILT_SEED + r}_shard0.pt'
    traj2 = ' '.join(f'{l2}/traj_s{TRAJ_SEED}_shard{k}.pt' for k in range(T2_SHARDS))
    base3 = ' '.join(f'{l3}/base_s{BASE_SEED}_shard{k}.pt' for k in range(N3_SHARDS))
    traj3 = ' '.join(f'{l3}/traj_s{TRAJ_SEED}_shard{k}.pt' for k in range(N3_SHARDS))
    if phase == 'l2-gen1':
        cmds = [py('generate.py', f'--mode base {L2} --n {S["n2"]} --batch 1000 --seed {BASE_SEED + r} --out {l2}') for r in REPS]
        cmds += [py('generate.py', f'--mode base {L2} --n {S["n2"]} --batch 1000 --seed {SIR_SEED} --shard {k} --out {l2}')
                 for k in range(N_SIR_SHARDS)]
        cmds += [py('generate.py', f'--mode traj {L2} --n {S["traj2"]} --batch 512 --grad-batch 256 --band-abar {BANDS2} '
                    f'--seed {TRAJ_SEED} --shard {k} --out {l2}') for k in range(T2_SHARDS)]
        return [cmds[k::4] for k in range(4)]
    if phase == 'l2-gen2':
        return [[py('generate.py', f'--mode lidar {L2} --n {S["n2"]} --batch 1000 --seed {TILT_SEED + r} --target {c} '
                    f'--base-pool {base2(r)} --out {l2}')] for c in classes(root, 'l2') for r in REPS]
    if phase == 'l2-eval':
        sir = ' '.join(f'{l2}/base_s{SIR_SEED}_shard{k}.pt' for k in range(N_SIR_SHARDS))
        res = []
        for c in classes(root, 'l2'):
            for r in REPS:
                h = (r + 1) % 3                                     # held-out pools for the diagnostic
                parts = 'pools,beta,boot,alpha,diag,plugin,mc,bellman' if r == 0 else 'pools,beta,boot,alpha,diag,bellman'
                res.append([py('eval_offline.py', f'{L2} --traj {traj2} --base {base2(r)} --tilt {lidar2(c, r)} '
                               f'--heldout-base {base2(h)} --heldout-tilt {lidar2(c, h)} --target {c} --parts {parts} '
                               f'--n-boot {S["boot"]} --batch 256 --grad-batch 64 --out {l2}/eval_c{c}_lidar_r{r}.pt')])
            res.append([py('eval_offline.py', f'{L2} --traj {traj2} --base {base2(0)} --tilt-sir {sir} --n-tilt {S["n2"]} '
                           f'--target {c} --parts pools,beta,boot,alpha,bellman --n-boot {S["boot"]} --batch 256 '
                           f'--grad-batch 64 --out {l2}/eval_c{c}_sir.pt')])
        return res
    if phase == 'l2-analyze':
        return [[py('analyze.py', f'--eval {l2}/eval_c*.pt --base {base2(0)} --out {l2}/analysis')]]
    if phase in ('l2-down', 'l2-down-eval') and not gate_l2(root)[0] and os.environ.get('D1_FORCE_GATE') != '1':
        return [['echo "level 2 did not pass, block 7 skipped; see l2/analysis"']] * COUNTS[phase]
    if phase == 'l2-down':
        cmds = [py('downstream.py', f'sample {L2} --config {cfg} --base {base2(0)} --tilt {lidar2(c, 0)} --target {c} '
                   f'--n {S["down"]} --batch 512 --grad-batch 256 --out {l2}/samples')
                for c in classes(root, 'l2') for cfg in DOWN_CONFIGS]
        return [cmds[k::6] for k in range(6)]
    if phase == 'l2-down-eval':
        return [[py('downstream.py', f'eval --samples {l2}/samples/*.pt --data-path {D}/data/torchvision '
                    f'--lpips-pairs {S["lpips"]} --out {l2}/downstream.json')]]
    if phase == 'l3-gen1':
        return [[py('generate.py', f'--mode base {L3} --n {S["base3"]} --batch {S["b3"]} --seed {BASE_SEED} --shard {k} --out {l3}'),
                 py('generate.py', f'--mode traj {L3} --n {S["traj3"]} --batch {S["b3"]} --grad-batch {S["g3"]} '
                    f'--band-abar {BANDS3} --half-traj --seed {TRAJ_SEED} --shard {k} --out {l3}')]
                for k in range(N3_SHARDS)]
    if phase == 'l3-eval1':
        return [[py('eval_offline.py', f'{L3} --traj {traj3} --base {base3} --target {c} --parts beta '
                    f'--batch {S["b3"]} --grad-batch {S["g3"]} --out {l3}/eval_c{c}_base.pt') for c in L3_CLASSES]
                + [f'python -B plan.py --root {root} --choose-classes l3',
                   py('analyze.py', f'--eval {l3}/eval_c*_base.pt --base {base3} --level l3 --out {l3}/analysis1')]]
    if phase in ('l3-gen2', 'l3-eval2', 'l3-analyze2'):
        if not gate_l3(root):
            return [['echo "gate_l3 closed, see gate_l3.json"']] * COUNTS[phase]
        if phase == 'l3-gen2':
            return [[py('generate.py', f'--mode lidar {L3} --n {S["tilt3"]} --batch {S["b3"]} --seed {TILT_SEED} --shard {k} '
                        f'--target {c} --base-pool {base3} --out {l3}')] for c in classes(root, 'l3') for k in range(N3_TILT_SHARDS)]
        if phase == 'l3-eval2':
            return [[py('eval_offline.py', f'{L3} --traj {traj3} --base {base3} --tilt '
                        + ' '.join(f'{l3}/lidar_c{c}_s{TILT_SEED}_shard{k}.pt' for k in range(N3_TILT_SHARDS))
                        + f' --target {c} --parts pools,beta,plugin --batch {S["b3"]} --grad-batch {S["g3"]} '
                        f'--out {l3}/eval_c{c}_lidar.pt')] for c in classes(root, 'l3')]
        return [[py('analyze.py', f'--eval {l3}/eval_c*_lidar.pt --level l3 --out {l3}/analysis2')]]
    raise ValueError(phase)


def choose_classes(root, level):
    """The most and the least sparse class by 1 + chi^2 = E[R^2] / E[R]^2 on the base pool (lambda = 1)."""
    import torch
    sub = Path(root) / level
    paths = sorted(sub.glob(f'base_s{BASE_SEED}_shard*.pt'))
    lp = torch.cat([torch.load(p, map_location='cpu')['logp'] for p in paths]).double()
    r = torch.exp(lp)
    chi = (r * r).mean(0) / r.mean(0) ** 2
    cand = list(range(lp.shape[1])) if level == 'l2' else L3_CLASSES
    ranked = sorted(cand, key=lambda c: float(chi[c]))
    res = {'classes': [ranked[-1], ranked[0]], 'chi2_plus_1': {c: float(chi[c]) for c in cand}}
    tmp = Path(root) / f'.classes_{level}.{os.getpid()}.json'
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, Path(root) / f'classes_{level}.json')        # tasks of one array may run this concurrently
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
    if args.count:
        return print(COUNTS[args.phase])
    print('\n'.join(tasks(args.root, args.phase)[args.task]))


if __name__ == '__main__':
    main()
