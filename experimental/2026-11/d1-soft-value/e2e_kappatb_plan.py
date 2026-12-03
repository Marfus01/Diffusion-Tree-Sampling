"""Constant-kappa average kappa A–b + (1 - kappa) B–c (downstream.py --config kappa_mix) on the tilt pools
generated at A–b's best s (e2e_tiltbest_plan.py, TILTBEST), window timestep > 200. kappa = 1 is A–b,
which does not use the tilt pool; its samples are in the coefficient sweep (e2e_scale_plan.py).

Base subset, subset seed 500 + r and noise seed 900 + r as in e2e_kappa_plan.py, so the files of this run
are paired sample by sample with the kappa run on the e2e tilt pools. File tags end in _tb.
Stages (one array task per index):
  debug       1 task: class 1, r = 0, s = 4: kappa = 1 and kappa = 0 at N = 50, kappa = 0.5 at N = 10^4.
  sample      8 tasks: every (class, r, kappa, N, s) command, sorted by N and dealt round-robin, so each
              task has the same number of commands of each N.
  eval        6 tasks (class, r): downstream.py eval of this run's files of (class, r) and the e2e
              unguided file, with pi*_0 represented by the unguided stage-1 base pools (--target-ref).
  extra       6 tasks (class, r): the points of D1_EXTRA, entries class:kappa:N:s separated by commas.
  eval_extra  6 tasks (class, r): eval of the extra files, written to eval_c{c}_r{r}_extra.json.
Usage: python e2e_kappatb_plan.py --root <run root> --run <S1-run root> --prev <e2e root> --stage <stage> --task i
"""
import argparse
import os

from e2e_plan import CLASSES, D, L2, N_SAMPLES, REPS, py

TILTBEST = f'{D}/experiments/d1/S1-tiltbest/20261203-tiltbest'
KAPPAS = [0, 0.25, 0.5, 0.75]
SIZES = [50, 1000, 10000]
SCALES = {1: [2, 4, 8], 3: [1, 2, 4]}
N_SAMPLE_TASKS = 8
COUNTS = {'debug': 1, 'sample': N_SAMPLE_TASKS, 'eval': 6, 'extra': 6, 'eval_extra': 6}


def extra_points(c):
    pts = [e.split(':') for e in os.environ.get('D1_EXTRA', '').split(',') if e]
    return [(float(k), int(n), float(s)) for cc, k, n, s in pts if int(cc) == c]


def tag(r, n, s, k):
    return f'r{r}_w80_n{n}_s{s:g}_k{k:g}_tb'


def sample_cmd(run, c, r, k, n, s, root):
    common = (f'sample {L2} --target {c} --n {N_SAMPLES} --batch 1280 --grad-batch 256 --seed {900 + r} --rep {r} '
              f'--guide-t-min 200 --out {root}/samples --config kappa_mix')
    return py('downstream.py', f'{common} --kappa {k:g} --scale {s:g} --base {run}/l2/base_s{101 + r}_shard0.pt '
                               f'--tilt {TILTBEST}/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt '
                               f'--pool-n {n} --pool-seed {500 + r} --tag {tag(r, n, s, k)}')


def commands(root, run, prev, stage, task):
    if stage == 'debug':
        return [sample_cmd(run, 1, 0, k, n, 4, root) for k, n in ((1, 50), (0, 50), (0.5, 10000))]
    if stage == 'sample':
        pts = sorted(((n, c, r, k, s) for c in CLASSES for r in REPS for k in KAPPAS for n in SIZES for s in SCALES[c]))
        return [sample_cmd(run, c, r, k, n, s, root) for n, c, r, k, s in pts[task::N_SAMPLE_TASKS]]
    c, r = CLASSES[task // 3], REPS[task % 3]
    ref = ' '.join([f'{run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{run}/l2/base_s201_shard{q}.pt' for q in range(5)])
    ev = lambda files, out: py('downstream.py', f'eval --samples {prev}/samples/samples_zero_c{c}_r{r}.pt {files} '
                                                f'--target-ref {ref} --data-path {D}/data/torchvision --lpips-pairs 2000 '
                                                f'--out {out}')
    s_dir = f'{root}/samples/samples_kappa_mix_c{c}'
    if stage == 'eval':
        return [ev(f'{s_dir}_r{r}_w80_*_tb.pt', f'{root}/eval_c{c}_r{r}.json')]
    pts = extra_points(c)
    if not pts:
        return []
    if stage == 'extra':
        return [sample_cmd(run, c, r, k, n, s, root) for k, n, s in pts]
    if stage == 'eval_extra':
        return [ev(' '.join(f'{s_dir}_{tag(r, n, s, k)}.pt' for k, n, s in pts), f'{root}/eval_c{c}_r{r}_extra.json')]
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
