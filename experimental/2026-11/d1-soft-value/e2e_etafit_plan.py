"""Union-pool estimator with the tilt-pool source family fitted by maximum likelihood (eta_fit.py), in the
end-to-end runs, window timestep > 200: downstream.py --config bar_mix_eta (mixture family) and bar_pow_eta
(power family), each on the e2e tilt pools (A–b at s = 1, 'old', from PREV) and on the tilt-best pools (A–b at
its best s, 'new', TILTBEST), with (eta, log Z) of that (class, N, r, pool) read from <root>/fit/eta_fit.json.

Base subset, subset seed 500 + r and noise seed 900 + r as in the coefficient sweep, so the files are paired
sample by sample with A–b, the concatenated pool, BAR and the constant-kappa runs. File tags end in _old or _tb.
Stages (one array task per index):
  debug       1 task: class 1, r = 0, s = 4, old pool, N = 50: bar_mix_eta forced to eta = 1 with the BAR
              log Z_hat (equal pixel for pixel to the sweep's BAR file) and bar_pow_eta forced to eta = 0
              (equal to the sweep's concatenated file); bar_mix_eta at N = 10^4 with fitted parameters for timing.
  sample      8 tasks: every (class, r, family, pool, N, s) command, sorted by N and dealt round-robin.
  eval        6 tasks (class, r): downstream.py eval of this run's files of (class, r) and the e2e unguided
              file, with pi*_0 represented by the unguided stage-1 base pools (--target-ref).
  extra       6 tasks (class, r): the points of D1_EXTRA, entries class:config:pool:N:s separated by commas.
  eval_extra  6 tasks (class, r): eval of the extra files, written to eval_c{c}_r{r}_extra.json.
Usage: python e2e_etafit_plan.py --root <run root> --run <S1-run root> --prev <e2e root> --stage <stage> --task i
"""
import argparse
import os

from e2e_plan import CLASSES, D, L2, N_SAMPLES, REPS, py

TILTBEST = f'{D}/experiments/d1/S1-tiltbest/20261203-tiltbest'
CONFIGS = ('bar_mix_eta', 'bar_pow_eta')
POOLS = ('old', 'new')
SIZES = [50, 1000, 10000]
SCALES = {1: [2, 4, 8], 3: [1, 2, 4]}
N_SAMPLE_TASKS = 8
COUNTS = {'debug': 1, 'sample': N_SAMPLE_TASKS, 'eval': 6, 'extra': 6, 'eval_extra': 6}
SUFFIX = {'old': 'old', 'new': 'tb'}


def extra_points(c):
    pts = [e.split(':') for e in os.environ.get('D1_EXTRA', '').split(',') if e]
    return [(cfg, pool, int(n), float(s)) for cc, cfg, pool, n, s in pts if int(cc) == c]


def tag(r, n, s, pool):
    return f'r{r}_w80_n{n}_s{s:g}_{SUFFIX[pool]}'


def sample_cmd(run, prev, c, r, cfg, pool, n, s, root, extra='', suffix=''):
    tilt = (prev if pool == 'old' else TILTBEST) + f'/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt'
    common = (f'sample {L2} --target {c} --n {N_SAMPLES} --batch 1280 --grad-batch 256 --seed {900 + r} --rep {r} '
              f'--guide-t-min 200 --out {root}/samples --config {cfg}')
    return py('downstream.py', f'{common} --scale {s:g} --base {run}/l2/base_s{101 + r}_shard0.pt --tilt {tilt} '
                               f'--pool-n {n} --pool-seed {500 + r} --eta-fit {root}/fit/eta_fit.json '
                               f'--eta-key c{c}_n{n}_r{r}_{pool} --tag {tag(r, n, s, pool)}{suffix}{extra}')


def commands(root, run, prev, stage, task):
    if stage == 'debug':
        return [sample_cmd(run, prev, 1, 0, 'bar_mix_eta', 'old', 50, 4, root, ' --force-eta 1 --force-log-z bar', '_dbg1'),
                sample_cmd(run, prev, 1, 0, 'bar_pow_eta', 'old', 50, 4, root, ' --force-eta 0', '_dbg0'),
                sample_cmd(run, prev, 1, 0, 'bar_mix_eta', 'old', 10000, 4, root)]
    if stage == 'sample':
        pts = sorted((n, c, r, cfg, pool, s) for c in CLASSES for r in REPS for cfg in CONFIGS for pool in POOLS
                     for n in SIZES for s in SCALES[c])
        return [sample_cmd(run, prev, c, r, cfg, pool, n, s, root) for n, c, r, cfg, pool, s in pts[task::N_SAMPLE_TASKS]]
    c, r = CLASSES[task // 3], REPS[task % 3]
    ref = ' '.join([f'{run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{run}/l2/base_s201_shard{q}.pt' for q in range(5)])
    ev = lambda files, out: py('downstream.py', f'eval --samples {prev}/samples/samples_zero_c{c}_r{r}.pt {files} '
                                                f'--target-ref {ref} --data-path {D}/data/torchvision --lpips-pairs 2000 '
                                                f'--out {out}')
    if stage == 'eval':
        return [ev(' '.join(f'{root}/samples/samples_{cfg}_c{c}_r{r}_w80_*_{SUFFIX[p]}.pt' for cfg in CONFIGS for p in POOLS),
                   f'{root}/eval_c{c}_r{r}.json')]
    pts = extra_points(c)
    if not pts:
        return []
    if stage == 'extra':
        return [sample_cmd(run, prev, c, r, cfg, pool, n, s, root) for cfg, pool, n, s in pts]
    if stage == 'eval_extra':
        return [ev(' '.join(f'{root}/samples/samples_{cfg}_c{c}_{tag(r, n, s, pool)}.pt' for cfg, pool, n, s in pts),
                   f'{root}/eval_c{c}_r{r}_extra.json')]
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
