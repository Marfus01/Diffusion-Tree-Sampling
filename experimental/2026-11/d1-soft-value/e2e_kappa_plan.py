"""Constant-kappa average of the two single-pool estimators, kappa A–b + (1 - kappa) B–c, in the
end-to-end runs (e2e_plan.py), window timestep > 200. kappa = 1 is A–b, whose samples are in the
coefficient sweep (e2e_scale_plan.py) and are not rerun.

Reuses the tilt pools of the e2e run (PREV). Stages (one array task per index):
  debug       1 task: kappa = 1, class 1, r = 0, N = 50, s = 4 (the same image as the sweep's A–b file)
              and kappa = 0.5, N = 10^4, s = 4, then eval of both.
  sample      6 tasks (class, r): for kappa in KAPPAS, N in SIZES and s in SCALES[class], noise seed 900 + r.
  eval        6 tasks (class, r): downstream.py eval of this run's files of (class, r) and the e2e
              unguided file, with pi*_0 represented by the unguided stage-1 base pools (--target-ref).
  extra       6 tasks (class, r): the points of D1_EXTRA, entries class:kappa:N:s separated by commas.
  eval_extra  6 tasks (class, r): eval of the extra files, written to eval_c{c}_r{r}_extra.json.
Usage: python e2e_kappa_plan.py --root <run root> --run <S1-run root> --prev <e2e root> --stage <stage> --task i
"""
import argparse
import os

from e2e_plan import CLASSES, D, L2, N_SAMPLES, REPS, py

KAPPAS = [0, 0.25, 0.5, 0.75]
SIZES = [50, 1000, 10000]
SCALES = {1: [4, 8, 12.5], 3: [2, 4, 8]}
COUNTS = {'debug': 1, 'sample': 6, 'eval': 6, 'extra': 6, 'eval_extra': 6}


def extra_points(c):
    pts = [e.split(':') for e in os.environ.get('D1_EXTRA', '').split(',') if e]
    return [(float(k), int(n), float(s)) for cc, k, n, s in pts if int(cc) == c]


def tag(r, n, s, k):
    return f'r{r}_w80_n{n}_s{s:g}_k{k:g}'


def commands(root, run, prev, stage, task):
    c, r = (1, 0) if stage == 'debug' else (CLASSES[task // 3], REPS[task % 3])
    base = f'{run}/l2/base_s{101 + r}_shard0.pt'
    tilt = lambda n: f'{prev}/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt'
    common = (f'sample {L2} --target {c} --n {N_SAMPLES} --batch 1280 --grad-batch 256 --seed {900 + r} --rep {r} '
              f'--guide-t-min 200 --out {root}/samples --config kappa_mix')
    one = lambda k, n, s: py('downstream.py', f'{common} --kappa {k:g} --scale {s:g} --base {base} --tilt {tilt(n)} '
                                              f'--pool-n {n} --pool-seed {500 + r} --tag {tag(r, n, s, k)}')
    ref = ' '.join([f'{run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{run}/l2/base_s201_shard{q}.pt' for q in range(5)])
    ev = lambda files, out: py('downstream.py', f'eval --samples {prev}/samples/samples_zero_c{c}_r{r}.pt {files} '
                                                f'--target-ref {ref} --data-path {D}/data/torchvision --lpips-pairs 2000 '
                                                f'--out {out}')
    s_dir = f'{root}/samples/samples_kappa_mix_c{c}'
    if stage == 'debug':
        pts = [(1, 50, 4), (0.5, 10000, 4)]
        return [one(*p) for p in pts] + [ev(' '.join(f'{s_dir}_{tag(r, n, s, k)}.pt' for k, n, s in pts),
                                            f'{root}/eval_debug.json')]
    if stage == 'sample':
        return [one(k, n, s) for k in KAPPAS for n in SIZES for s in SCALES[c]]
    if stage == 'eval':
        return [ev(f'{s_dir}_r{r}_w80_*.pt', f'{root}/eval_c{c}_r{r}.json')]
    pts = extra_points(c)
    if not pts:
        return []
    if stage == 'extra':
        return [one(k, n, s) for k, n, s in pts]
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
