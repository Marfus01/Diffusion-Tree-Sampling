"""Tilt pools built by FK-SMC (smc_pool.py) and end-to-end guided sampling on them, window timestep > 200.

Pools per (class, N, r): K = N particles on the N-subset of base pool r (subset seed 500 + r), noise seed 401 + r with
shard N (the noise of the existing A–b pools of the same (class, N, r)); twist M^A for t >= 11, exp(lambda r(x0c))
for t <= 10; shift s grad log M^A with s = 1 (smc1, ctl1) or s = s_A*(class, N) (smcA, ctlA), plug-in shift with
coefficient 1 after; smc = resampling and endpoint masses, ctl = no resampling, equal masses downstream.
Downstream configurations (downstream.py), noise seed 900 + r, s in SCALES[class]:
  bc     B–c, kappa_mix kappa = 0; SMC pools with the masses m_i (--tilt-mass smc)
  k75    kappa = 0.75 A–b (base subset) + 0.25 B–c; SMC pools with m_i
  cat    concatenated pool, equal masses on every pool
  bar    BAR mixture (eta = 1, alpha = 1/2); SMC pools with union masses 1/(2N), m_i/2 in weights and fixed point
  k75pa  kappa = 0.75 with B–c reweighted by the power-family eta fitted with every atom counted once (smcpool_fit 'pow')
  k75pb  SMC pools only: kappa = 0.75 with B–c weights K m_i R^-eta, K m_i R^(1-eta), eta from the mass-weighted fit
Stages (one array task per index):
  debug     1 task: class 1, r = 0 in <root>/debug: SMC pools at N = 50 for s = 1 and 8; controls at N = 50, s = 1,
            with and without the Tweedie shift, stored trajectories, the path checks (smcpool_check.py path; the
            run without the shift against the S1-e2e pool); SMC pool at N = 10^3, s = 1 for timing; BAR with masses
            on the N = 50, s = 1 SMC pool at s = 4 and its eval.
  pool      8 tasks: the 24 units (class, r, s_build, smc|ctl), three per task, each one smc_pool.py call for all N.
  sample    8 tasks: every downstream command, sorted by N and dealt round-robin, then downstream.py eval of the
            task's files and the S1-e2e unguided files of their (class, r) into eval_t{task}.json.
  pooleval  1 task: smcpool_pooleval.py.
  extra     8 tasks: the points of D1_EXTRA (class:cfg:pool:N:s, comma-separated) dealt round-robin, with their eval
            into eval_extra_t{task}.json.
smcpool_fit.py (login node) runs between pool and sample: the downstream k75pa / k75pb read <root>/fit/eta_fit.json.
Usage: python e2e_smcpool_plan.py --root <run root> --run <S1-run root> --prev <e2e root> --stage <stage> --task i
"""
import argparse
import os

from e2e_bceta_plan import TILTBEST
from e2e_plan import CLASSES, D, L2, N_SAMPLES, REPS, py
from smcpool_fit import S_A, SIZES

SCALES = {1: [2, 4, 8], 3: [1, 2, 4]}
POOLS = ('smc1', 'smcA', 'ctl1', 'ctlA')
CFGS = ('bc', 'k75', 'cat', 'bar', 'k75pa', 'k75pb')
N_TASKS = 8
COUNTS = {'debug': 1, 'pool': N_TASKS, 'sample': N_TASKS, 'pooleval': 1, 'extra': N_TASKS}


def pool_path(root, c, r, n, pool):
    s = 1 if pool.endswith('1') else S_A[c][n]
    return f'{root}/pools/{pool[:3]}_c{c}_r{r}_n{n}_b{s:g}.pt'


def build(root, run, c, r, s, kind):
    scales = ','.join(f'{(1 if s == 1 else S_A[c][n]):g}' for n in SIZES)
    return py('smc_pool.py', f'{L2} --target {c} --base-pool {run}/l2/base_s{101 + r}_shard0.pt '
                             f'--sizes {",".join(map(str, SIZES))} --scales {scales} --pool-seed {500 + r} --seed {401 + r} '
                             f'--kind {kind} --out {root}/pools')


def tag(r, n, s, cfg, pool):
    return f'r{r}_w80_n{n}_s{s:g}_{cfg}_{pool}'


def config_args(root, c, r, n, cfg, pool):
    mass = ' --tilt-mass smc' if pool.startswith('smc') else ''
    fit = f' --eta-fit {root}/fit/eta_fit.json --eta-family power --eta-key c{c}_n{n}_r{r}_{pool}'
    return {'bc': ('kappa_mix', f' --kappa 0{mass}'), 'k75': ('kappa_mix', f' --kappa 0.75{mass}'),
            'cat': ('concatenated', ''), 'bar': ('bar_mixture', mass),
            'k75pa': ('kappa_mix', f' --kappa 0.75{fit}'), 'k75pb': ('kappa_mix', f' --kappa 0.75{fit}_w{mass}')}[cfg]


def sample_cmd(root, run, c, r, cfg, pool, n, s, tilt=None, out=None):
    config, extra = config_args(root, c, r, n, cfg, pool)
    return py('downstream.py', f'sample {L2} --target {c} --n {N_SAMPLES} --batch 1280 --grad-batch 256 --seed {900 + r} '
                               f'--rep {r} --guide-t-min 200 --out {out or root + "/samples"} --config {config}{extra} '
                               f'--scale {s:g} --base {run}/l2/base_s{101 + r}_shard0.pt --tilt {tilt or pool_path(root, c, r, n, pool)} '
                               f'--pool-n {n} --pool-seed {500 + r} --tag {tag(r, n, s, cfg, pool)}')


def sample_file(root, c, r, cfg, pool, n, s, out=None):
    config = config_args(root, c, r, n, cfg, pool)[0]
    return f'{out or root + "/samples"}/samples_{config}_c{c}_{tag(r, n, s, cfg, pool)}.pt'


def eval_cmd(run, prev, points, out):
    ref = ' '.join([f'{run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{run}/l2/base_s201_shard{q}.pt' for q in range(5)])
    zero = ' '.join(f'{prev}/samples/samples_zero_c{c}_r{r}.pt' for c, r in sorted({(p[0], p[1]) for p in points}))
    return py('downstream.py', f'eval --samples {zero} {" ".join(p[-1] for p in points)} --target-ref {ref} '
                               f'--data-path {D}/data/torchvision --lpips-pairs 2000 --out {out}')


def grid():
    return sorted((n, c, r, cfg, pool, s) for c in CLASSES for r in REPS for n in SIZES for s in SCALES[c]
                  for pool in POOLS for cfg in CFGS if not (cfg == 'k75pb' and not pool.startswith('smc')))


def extra_points():
    pts = [e.split(':') for e in os.environ.get('D1_EXTRA', '').split(',') if e]
    return sorted((int(n), int(c), r, cfg, pool, float(s)) for c, cfg, pool, n, s in pts for r in REPS)


def commands(root, run, prev, stage, task):
    if stage == 'debug':
        dbg = f'{root}/debug'
        smc = lambda s, n, kind, flags='': py('smc_pool.py', f'{L2} --target 1 --base-pool {run}/l2/base_s101_shard0.pt '
                                                             f'--sizes {n} --scales {s} --pool-seed 500 --seed 401 '
                                                             f'--kind {kind} --out {dbg}/pools{flags}')
        return [smc(1, 50, 'smc'), smc(8, 50, 'smc'),
                smc(1, 50, 'ctl', ' --keep-traj --tag _traj'), smc(1, 50, 'ctl', ' --keep-traj --no-tail --tag _notail'),
                smc(1, 1000, 'smc'),
                py('smcpool_check.py', f'path --pool {dbg}/pools/ctl_c1_r0_n50_b1_traj.pt'),
                py('smcpool_check.py', f'path --pool {dbg}/pools/ctl_c1_r0_n50_b1_notail.pt '
                                       f'--old-pool {prev}/tilt/lidar_c1_s401_shard50.pt'),
                sample_cmd(root, run, 1, 0, 'bar', 'smc1', 50, 4, tilt=f'{dbg}/pools/smc_c1_r0_n50_b1.pt', out=f'{dbg}/samples'),
                eval_cmd(run, prev, [(1, 0, sample_file(root, 1, 0, 'bar', 'smc1', 50, 4, out=f'{dbg}/samples'))],
                         f'{dbg}/eval_debug.json')]
    if stage == 'pool':
        units = [(c, r, s, kind) for kind in ('smc', 'ctl') for s in (1, 'A') for c in CLASSES for r in REPS]
        return [build(root, run, c, r, s, kind) for c, r, s, kind in units[task::N_TASKS]]
    if stage == 'pooleval':
        return [py('smcpool_pooleval.py', f'--root {root} --run {run} --prev {prev} --tiltbest {TILTBEST} --out {root}/pooleval')]
    pts = (grid() if stage == 'sample' else extra_points())[task::N_TASKS]
    if not pts:
        return []
    cmds = [sample_cmd(root, run, c, r, cfg, pool, n, s) for n, c, r, cfg, pool, s in pts]
    files = [(c, r, sample_file(root, c, r, cfg, pool, n, s)) for n, c, r, cfg, pool, s in pts]
    name = 'eval' if stage == 'sample' else 'eval_extra'
    return cmds + [eval_cmd(run, prev, files, f'{root}/{name}_t{task}.json')]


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
