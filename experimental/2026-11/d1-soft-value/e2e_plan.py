"""End-to-end guided sampling at level 2 (CIFAR-10) with small pools and a restricted guidance window.

Stages (one array task per index, run by e2e.sbatch):
  tilt    2 tasks (class 1, 3): for each replicate r and pool size N, N tilt samples guided by A–b on the
          N-subset of base pool r (subset seed 500 + r), guidance only at timesteps > 200 (the first 80%
          of the 1000-step schedule, as LiDAR on SD v1.5).
  sample  6 tasks (class, r): the unguided run, and for each window (timestep > 200, > 600) plug-in and,
          for each N, A–b, A–b on 2N base samples, the concatenated pool and the BAR mixture on the
          N-subset of base pool r plus its N tilt samples. All runs of task (class, r) share the noise
          seed 900 + r, so configurations are compared on the same initial and step noise.
  eval    4 tasks (class, window): downstream.py eval over the unguided files and the window's files.
The base pools are those of the stage-1 run (RUN, its l2/ directory).
Usage: python e2e_plan.py --root <run root> --run <S1-run root> --stage <stage> [--task i | --count]
"""
import argparse
import os

D = '$HOME/run/dts'
M = f'{D}/scratch/d1/models'
L2 = (f'--model cifar10 --ckpt {M}/openai_cifar10.pt --tfg {D}/third_party/Training-Free-Guidance --steps 50 '
      f'--clf-kind edadaltocg --clf-path {D}/scratch/classifiers/edadaltocg_resnet18_cifar10/pytorch_model.bin')
SMALL = os.environ.get('D1_SMALL') == '1'
CLASSES, REPS = [1, 3], [0, 1, 2]
SIZES = [10, 50] if SMALL else [10, 50, 100, 1000, 10000]
WINDOWS = {'w80': 200, 'w40': 600}
N_SAMPLES = 64 if SMALL else 2560
COUNTS = {'tilt': 2, 'sample': 6, 'eval': 4}


def py(script, args):
    return f'python -B {script} {args}'


def commands(root, run, stage, task):
    base = lambda r: f'{run}/l2/base_s{101 + r}_shard0.pt'
    tilt = lambda c, r, n: f'{root}/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt'
    if stage == 'tilt':
        c = CLASSES[task]
        return [py('generate.py', f'--mode lidar {L2} --n {n} --batch {min(n, 1000)} --seed {401 + r} --shard {n} '
                                  f'--target {c} --base-pool {base(r)} --pool-n {n} --pool-seed {500 + r} '
                                  f'--guide-t-min 200 --out {root}/tilt')
                for r in REPS for n in SIZES]
    if stage == 'sample':
        c, r = CLASSES[task // 3], REPS[task % 3]
        common = f'sample {L2} --target {c} --n {N_SAMPLES} --batch 1280 --grad-batch 256 --seed {900 + r} --rep {r} --out {root}/samples'
        cmds = [py('downstream.py', f'{common} --config zero --tag r{r}')]
        for w, tmin in WINDOWS.items():
            cmds.append(py('downstream.py', f'{common} --config plug_in --guide-t-min {tmin} --tag r{r}_{w}'))
            for n in SIZES:
                for cfg in ('lidar', 'lidar_2n', 'concatenated', 'bar_mixture'):
                    if cfg == 'lidar_2n' and 2 * n > 10_000:
                        continue
                    cmds.append(py('downstream.py', f'{common} --config {cfg} --base {base(r)} --tilt {tilt(c, r, n)} '
                                                    f'--pool-n {n} --pool-seed {500 + r} --guide-t-min {tmin} --tag r{r}_{w}_n{n}'))
        return cmds
    if stage == 'eval':
        c, w = CLASSES[task // 2], list(WINDOWS)[task % 2]
        lp = 200 if SMALL else 2000
        files = f'{root}/samples/samples_zero_c{c}_r*.pt {root}/samples/samples_*_c{c}_r*_{w}*.pt'
        return [py('downstream.py', f'eval --samples {files} --data-path {D}/data/torchvision '
                                    f'--lpips-pairs {lp} --out {root}/eval_c{c}_{w}.json')]
    raise ValueError(stage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--stage', choices=list(COUNTS), required=True)
    ap.add_argument('--task', type=int)
    ap.add_argument('--count', action='store_true')
    args = ap.parse_args()
    if args.count:
        return print(COUNTS[args.stage])
    print('\n'.join(commands(args.root, args.run, args.stage, args.task)))


if __name__ == '__main__':
    main()
