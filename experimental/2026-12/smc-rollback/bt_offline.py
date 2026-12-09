"""Offline readings of the bridge estimators (bt_lib) on the populations and archived events of 中点 bridge 估值的超参与
同预算比较.

Node groups:
  cells   populations 0-3 of the time-profile run (128 base trajectories per seed, landscape.trajectories replayed with
          landscape.generators(seed, c)['traj']), group key c<c>_p<pop>_t<t>; the 12-cell grid uses t in CELL_TS, the
          stopping-rule diagnostic t in FINE_TS. The replayed Tweedie readings are checked against budget_c<c>_s<seed>.npz.
  events  the FK + DAS resampling events archived by budget_smc.py (smc_c<c>_s<seed>.npz, K = 128, states before
          resampling), group key e_c<c>_s<seed>_t<t>; mu, eps and x0c recomputed at the state (not counted), the log p of
          x0c checked against the archive.
Task file (JSON): {"configs": [config, ...]}, config = bt_lib config dict plus 'sets' (subset of cells, fine, events)
and 'rep' (independent repetition index, default 0). Per node group the configs expand to kernels (bt_lib.effective);
equal kernels (same kernel_key, rep included) are computed once with the largest n any config needs, and every config
reads its own n_t as a prefix (trajectory-major noise, bt_lib.TrajNoise keyed by (set, group, bt_lib.noise_key): the
jump-type kernels from one endpoint to one readout time share their draws, so the bridge, forward-noise and
point-endpoint variants and the eta values are compared on common noise). Endpoints
z^(m) are computed once per node group. The pass counter is checked against the per-node cost of every kernel.
Output: <out>/bt_<tag>.npz with '<group>|<kernel key>' -> [128, n_max] float32 readings ([128, 4] float64 for Taylor),
<out>/bt_<tag>.json with groups, kernels, n_max, replay checks, passes and seconds per kernel kind.
Usage: python bt_offline.py <L2 model args> --task <json> --cls c --kind cells|events --idx 0,1 --tag <tag>
       --budget-run <time-profile run> --smc-run <time-profile-smc run> --out <dir>
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import bt_lib as L
import landscape
from image_models import Classifier, TFGDiffusion, use_tf32

CELL_TS = (29, 25, 21, 17, 13, 9)
FINE_TS = (29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 7, 5)


def applies(cfg, kind, t):
    sets = cfg.get('sets', ('cells',))
    if kind == 'events':
        return 'events' in sets
    return ('cells' in sets and t in CELL_TS) or ('fine' in sets and t in FINE_TS)


def expand(cfgs, kind, t):
    """{kernel key: (kernel, n_max)} of the configs at a node group of the given kind at time t."""
    out = {}
    for c in cfgs:
        if not applies(c, kind, t):
            continue
        k, n, _, _ = L.effective(c, t)
        key = L.kernel_key(k, c.get('rep', 0))
        out[key] = (k, max(n, out.get(key, (None, 0))[1]))
    return out


def per_node_cost(k, n, cached):
    """(forward, backward) passes per node of kernel k with n trajectories; the endpoint is free when cached."""
    kind = k['kind']
    if kind == 'ch':
        return n, 0
    if kind == 'taych':
        return 1, 1
    if kind == 'mj':
        return k['J'] * n, 0
    if kind == 'pb':
        return (k['k'] + 1) * n, 0
    ep = 0 if (k['m'] == 1 or cached) else k['m'] - 1
    if kind == 'tay':
        return ep + 1, 1
    return ep + n, 0


def run_group(net, kernels, x, eps, mu, j, set_name, gkey, rec, timing, dev):
    z_cache = {}
    nkeys = {key: L.noise_key(k, int(key.rsplit('r=', 1)[1])) for key, (k, _) in kernels.items()}
    order = sorted(kernels, key=lambda key: (kernels[key][0]['kind'] not in ('oj', 'fwd', 'ptraw', 'ptcor', 'tay'),
                                             key))
    for key in order:
        k, n = kernels[key]
        cached = 'm' in k and k['m'] in z_cache
        f0, b0 = net.fwd, net.bwd
        torch.cuda.synchronize()
        t0 = time.time()
        noise = L.TrajNoise(x.shape[0], x.shape[1], dev, 'bt', set_name, gkey, nkeys[key])
        r = L.readings(net, k, n, x, eps, mu, j, noise, z_cache)
        torch.cuda.synchronize()
        dt = time.time() - t0
        fw, bw = per_node_cost(k, n, cached)
        assert (net.fwd - f0, net.bwd - b0) == (fw * x.shape[0], bw * x.shape[0]), (key, n, net.fwd - f0, fw)
        name = f'{gkey}|{key}'
        rec[name] = r.cpu().numpy().astype(np.float64 if k['kind'] in ('tay', 'taych') else np.float32)
        tk = timing[k['kind']]
        tk['seconds'] += dt
        tk['fwd'] += net.fwd - f0
        tk['bwd'] += net.bwd - b0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--task', required=True)
    ap.add_argument('--cls', type=int, required=True)
    ap.add_argument('--kind', choices=('cells', 'events'), required=True)
    ap.add_argument('--idx', required=True, help='population seeds (cells) or run seeds (events)')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--budget-run', required=True)
    ap.add_argument('--smc-run', required=True)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    cfgs = json.loads(Path(a.task).read_text())['configs']
    L.check_all([c for c in cfgs if c['fam'] != 'ch' or c.get('var')])
    diff = TFGDiffusion(a.model, a.ckpt, a.tfg, a.steps, dev)
    clf = Classifier(a.model, a.clf_kind, a.clf_path, a.tfg, a.preprocess, dev)
    base = landscape.Base(diff, clf, a.cls, a.batch)
    net = L.Net(diff, clf, a.cls, a.batch)
    n, c = diff.n_steps, a.cls
    idx = [int(v) for v in a.idx.split(',')]
    rec, timing = {}, defaultdict(lambda: {'seconds': 0.0, 'fwd': 0, 'bwd': 0})
    info = {'args': vars(a), 'groups': {}, 'kernels': {}}
    t_start = time.time()
    if a.kind == 'cells':
        ts = [t for t in FINE_TS if any(applies(cf, 'cells', t) for cf in cfgs)]
        for seed in idx:
            bd = np.load(Path(a.budget_run) / f'budget_c{c}_s{seed}.npz')
            bts = [int(t) for t in bd['ts']]
            keep = landscape.trajectories(base, 128, [n - t for t in ts],
                                          landscape.generators(seed, c, dev)['traj'])
            for t in ts:
                j = n - t
                x, mu, eps, x0c = keep[j]
                d = float(np.abs(base.logp(x0c).cpu().numpy() - bd['tweedie'][bts.index(t)]).max())
                if d > 1e-5:
                    raise RuntimeError(f'Tweedie replay differs from the budget run at seed {seed}, t={t}: {d}')
                gkey = f'c{c}_p{seed}_t{t}'
                ker = expand(cfgs, 'cells', t)
                run_group(net, ker, x, eps, mu, j, 'cells', gkey, rec, timing, dev)
                info['groups'][gkey] = {'t': t, 'replay_maxdiff': d, 'kernels': {k: v[1] for k, v in ker.items()}}
                info['kernels'].update({k: v[0] for k, v in ker.items()})
                print(json.dumps({'group': gkey, 'kernels': len(ker), 'fwd': net.fwd,
                                  'elapsed': round(time.time() - t_start, 1)}), flush=True)
    else:
        for seed in idx:
            ev = np.load(Path(a.smc_run) / f'smc_c{c}_s{seed}.npz')
            for t in (int(v) for v in ev['ts']):
                j = n - t
                x = torch.as_tensor(ev[f'e{t}_x'], device=dev)
                f0 = net.fwd
                mu, eps, x0c = net.mean(x, j)
                net.fwd = f0
                d = float(np.abs(base.logp(x0c).cpu().numpy() - ev[f'e{t}_logp']).max())
                if d > 1e-4:
                    raise RuntimeError(f'event state log p differs from the archive at seed {seed}, t={t}: {d}')
                gkey = f'e_c{c}_s{seed}_t{t}'
                ker = expand(cfgs, 'events', t)
                run_group(net, ker, x, eps, mu, j, 'events', gkey, rec, timing, dev)
                info['groups'][gkey] = {'t': t, 'replay_maxdiff': d, 'kernels': {k: v[1] for k, v in ker.items()}}
                info['kernels'].update({k: v[0] for k, v in ker.items()})
                print(json.dumps({'group': gkey, 'kernels': len(ker), 'fwd': net.fwd,
                                  'elapsed': round(time.time() - t_start, 1)}), flush=True)
    info['timing'] = dict(timing)
    info['fwd'], info['bwd'], info['seconds'] = net.fwd, net.bwd, time.time() - t_start
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'bt_{a.tag}.npz', **rec)
    (out / f'bt_{a.tag}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({'tag': a.tag, 'fwd': net.fwd, 'bwd': net.bwd, 'seconds': round(info['seconds'], 1),
                      'timing': info['timing']}), flush=True)


if __name__ == '__main__':
    main()
