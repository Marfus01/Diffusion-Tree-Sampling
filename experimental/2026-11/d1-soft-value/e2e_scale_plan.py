"""Sweep of the guidance coefficient s for the end-to-end runs (e2e_plan.py), window timestep > 200.

Reuses the tilt pools and the s = 1 samples of the e2e run (PREV). Stages (one array task per index):
  sample  6 tasks (class, r): for s in SCALES, plug-in and, for N in SIZES, A–b, the concatenated pool and
          the BAR mixture, all with the noise seed 900 + r of the e2e run (so s = 1 is that run's sample).
  eval    6 tasks (class, r): downstream.py eval of this run's files and the matching s = 1 and unguided
          files of PREV, with pi*_0 represented by the unguided stage-1 base pools (--target-ref).
Usage: python e2e_scale_plan.py --root <run root> --run <S1-run root> --prev <e2e root> --stage <stage> --task i
"""
import argparse

from e2e_plan import CLASSES, D, L2, N_SAMPLES, REPS, SMALL, py

SCALES = [4] if SMALL else [2, 4, 8, 12.5, 20]
SIZES = [10, 50] if SMALL else [50, 1000, 10000]
CONFIGS = ('lidar', 'concatenated', 'bar_mixture')
COUNTS = {'sample': 6, 'eval': 6}


def commands(root, run, prev, stage, task):
    c, r = CLASSES[task // 3], REPS[task % 3]
    base = f'{run}/l2/base_s{101 + r}_shard0.pt'
    tilt = lambda n: f'{prev}/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt'
    if stage == 'sample':
        common = (f'sample {L2} --target {c} --n {N_SAMPLES} --batch 1280 --grad-batch 256 --seed {900 + r} --rep {r} '
                  f'--guide-t-min 200 --out {root}/samples')
        cmds = []
        for s in SCALES:
            cmds.append(py('downstream.py', f'{common} --config plug_in --scale {s} --tag r{r}_w80_s{s}'))
            for n in SIZES:
                for cfg in CONFIGS:
                    cmds.append(py('downstream.py', f'{common} --config {cfg} --scale {s} --base {base} --tilt {tilt(n)} '
                                                    f'--pool-n {n} --pool-seed {500 + r} --tag r{r}_w80_n{n}_s{s}'))
        return cmds
    if stage == 'eval':
        p = f'{prev}/samples'
        old = [f'{p}/samples_zero_c{c}_r{r}.pt', f'{p}/samples_plug_in_c{c}_r{r}_w80.pt']
        old += [f'{p}/samples_{cfg}_c{c}_r{r}_w80_n{n}.pt' for n in SIZES for cfg in CONFIGS]
        ref = ' '.join([f'{run}/l2/base_s{101 + k}_shard0.pt' for k in REPS] + [f'{run}/l2/base_s201_shard{k}.pt' for k in range(5)])
        lp = 200 if SMALL else 2000
        return [py('downstream.py', f'eval --samples {" ".join(old)} {root}/samples/samples_*_c{c}_r{r}_w80*_s*.pt '
                                    f'--target-ref {ref} --data-path {D}/data/torchvision --lpips-pairs {lp} '
                                    f'--out {root}/eval_c{c}_r{r}.json')]
    raise ValueError(stage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--stage', choices=list(COUNTS), required=True)
    ap.add_argument('--task', type=int)
    ap.add_argument('--count', action='store_true')
    args = ap.parse_args()
    if args.count:
        return print(COUNTS[args.stage])
    print('\n'.join(commands(args.root, args.run, args.prev, args.stage, args.task)))


if __name__ == '__main__':
    main()
