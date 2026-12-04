"""Constant-kappa average kappa A–b + (1 - kappa) B–c(eta_hat) (downstream.py --config kappa_mix --eta-fit), where
B–c(eta_hat) reweights the tilt pool by the source family fitted for that (class, N, r, pool) in the etafit run
(ETAFIT, key c{c}_n{N}_r{r}_{old|new}): the power family q_1 ∝ p_0 R^eta here, the mixture family
q_1 = (1 - eta) p_0 + eta pi*_0 with its fitted (eta, log Z) through e2e_bcmix_plan.py. Window timestep > 200.
kappa = 0 is B–c(eta_hat) alone.
Old tilt pools: the e2e run (A–b at s = 1, PREV); new: the tilt-best run (A–b at its best s, TILTBEST).

Base subset, subset seed 500 + r and noise seed 900 + r as in the coefficient sweep, so the files are paired
sample by sample with the constant-kappa runs on both pools and with the etafit runs. File tags end in _pe_old
or _pe_tb (power) and _me_old or _me_tb (mixture).
Stages (one array task per index):
  debug       1 task: class 1, r = 0, s = 4, kappa = 0.75, old pool, N = 50 with eta forced to 1 (power: equal pixel
              for pixel to the kappa run's file) or to 0 in both families (mixture: the two files equal pixel for
              pixel, both are A–b on the tilt pool); new pool, N = 10^4 with the fitted parameters for timing.
  sample      8 tasks: every (class, r, kappa, pool, N, s) command, sorted by N and dealt round-robin.
  eval        6 tasks (class, r): downstream.py eval of this run's files of (class, r) and the e2e unguided
              file, with pi*_0 represented by the unguided stage-1 base pools (--target-ref).
  extra       6 tasks (class, r): the points of D1_EXTRA, entries class:kappa:pool:N:s separated by commas.
  eval_extra  6 tasks (class, r): eval of the extra files, written to eval_c{c}_r{r}_extra.json.
Usage: python e2e_bceta_plan.py --root <run root> --run <S1-run root> --prev <e2e root> --stage <stage> --task i
"""
import argparse
import os

from e2e_plan import CLASSES, D, L2, N_SAMPLES, REPS, py

TILTBEST = f'{D}/experiments/d1/S1-tiltbest/20261203-tiltbest'
ETAFIT = f'{D}/experiments/d1/S1-etafit/20261203-etafit/fit/eta_fit.json'
KAPPAS = [0, 0.75]
POOLS = ('old', 'new')
SIZES = [50, 1000, 10000]
SCALES = {1: [2, 4, 8], 3: [1, 2, 4]}
N_SAMPLE_TASKS = 8
COUNTS = {'debug': 1, 'sample': N_SAMPLE_TASKS, 'eval': 6, 'extra': 6, 'eval_extra': 6}
SUFFIX = {'old': 'old', 'new': 'tb'}
FAMILY_TAG = {'power': 'pe', 'mixture': 'me'}


def extra_points(c):
    pts = [e.split(':') for e in os.environ.get('D1_EXTRA', '').split(',') if e]
    return [(float(k), pool, int(n), float(s)) for cc, k, pool, n, s in pts if int(cc) == c]


def tag(r, n, s, k, pool, family='power'):
    return f'r{r}_w80_n{n}_s{s:g}_k{k:g}_{FAMILY_TAG[family]}_{SUFFIX[pool]}'


def sample_cmd(run, prev, c, r, k, pool, n, s, root, extra='', suffix='', family='power'):
    tilt = (prev if pool == 'old' else TILTBEST) + f'/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt'
    common = (f'sample {L2} --target {c} --n {N_SAMPLES} --batch 1280 --grad-batch 256 --seed {900 + r} --rep {r} '
              f'--guide-t-min 200 --out {root}/samples --config kappa_mix')
    return py('downstream.py', f'{common} --kappa {k:g} --scale {s:g} --base {run}/l2/base_s{101 + r}_shard0.pt '
                               f'--tilt {tilt} --pool-n {n} --pool-seed {500 + r} --eta-fit {ETAFIT} '
                               f'--eta-key c{c}_n{n}_r{r}_{pool} --eta-family {family} '
                               f'--tag {tag(r, n, s, k, pool, family)}{suffix}{extra}')


def commands(root, run, prev, stage, task, family='power'):
    cmd = lambda *a, **kw: sample_cmd(run, prev, *a, root=root, family=family, **kw)
    if stage == 'debug':
        if family == 'power':
            return [cmd(1, 0, 0.75, 'old', 50, 4, extra=' --force-eta 1', suffix='_dbg1'),
                    cmd(1, 0, 0.75, 'new', 10000, 4)]
        return [cmd(1, 0, 0.75, 'old', 50, 4, extra=' --force-eta 0', suffix='_dbg0'),
                sample_cmd(run, prev, 1, 0, 0.75, 'old', 50, 4, root, ' --force-eta 0', '_dbg0', 'power'),
                cmd(1, 0, 0.75, 'new', 10000, 4)]
    if stage == 'sample':
        pts = sorted((n, c, r, k, pool, s) for c in CLASSES for r in REPS for k in KAPPAS for pool in POOLS
                     for n in SIZES for s in SCALES[c])
        return [cmd(c, r, k, pool, n, s) for n, c, r, k, pool, s in pts[task::N_SAMPLE_TASKS]]
    c, r = CLASSES[task // 3], REPS[task % 3]
    ref = ' '.join([f'{run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{run}/l2/base_s201_shard{q}.pt' for q in range(5)])
    ev = lambda files, out: py('downstream.py', f'eval --samples {prev}/samples/samples_zero_c{c}_r{r}.pt {files} '
                                                f'--target-ref {ref} --data-path {D}/data/torchvision --lpips-pairs 2000 '
                                                f'--out {out}')
    s_dir, ft = f'{root}/samples/samples_kappa_mix_c{c}', FAMILY_TAG[family]
    if stage == 'eval':
        return [ev(f'{s_dir}_r{r}_w80_*_{ft}_old.pt {s_dir}_r{r}_w80_*_{ft}_tb.pt', f'{root}/eval_c{c}_r{r}.json')]
    pts = extra_points(c)
    if not pts:
        return []
    if stage == 'extra':
        return [cmd(c, r, k, pool, n, s) for k, pool, n, s in pts]
    if stage == 'eval_extra':
        return [ev(' '.join(f'{s_dir}_{tag(r, n, s, k, pool, family)}.pt' for k, pool, n, s in pts),
                   f'{root}/eval_c{c}_r{r}_extra.json')]
    raise ValueError(stage)


def main(family='power'):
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
    print('\n'.join(commands(args.root, args.run, args.prev, args.stage, args.task, family)))


if __name__ == '__main__':
    main()
