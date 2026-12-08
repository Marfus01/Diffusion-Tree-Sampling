"""Stream checks of oan.py (ODE 终点加噪全节点打分的修正与 bridge 变体) on one unit (default class 1, seed 0):
  noscore   base and <cfg>@noscore (every event plain) must agree bit for bit in the terminal states, log potentials,
            log weights, draws, terminal ESS, resampling counts, N_fam, NFE and the (state, runs) of every event group;
  perturb0  <cfg> and <cfg>@perturb0 (run 0's score stream reseeded) must agree bit for bit on runs 1..R-1 in the same
            per-run quantities, and differ on run 0;
  bridge    along one base chain of 64 particles, at every state j in [1, n - 2] the bridge of oan.py with z = x0c(x_j)
            and s' = t - 1 against the base step mu(x_j) + sigma_j e on the same noise e (max abs difference below
            BRIDGE_TOL).
Writes <out>/check_<cfg>.json and exits non-zero when a check fails.
Usage: python oan_check.py <L2 model args> --cfg all-fwd --out <dir> [--cls 1 --seed 0]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

import oan_plan as plan
from oan import OASampler, bridge_coef, parse
from rollback_diag import Classifier, TFGDiffusion, use_tf32
from schedule_diag import das_beta
from wave1 import Model


def run(diff, clf, u, cfg):
    model = Model(diff, clf, u['cls'], 1.0, das_beta(diff.n_steps, plan.GROUPS['das']))
    out = OASampler(model, parse(cfg), u['R'], u['K'], plan.seed_key(u), u['K']).run()
    out['nfe'] = model.nfe
    return out


def per_run(out, q, K):
    s = slice(q * K, (q + 1) * K)
    d = out['draws']
    dq = d[(d >= q * K) & (d < (q + 1) * K)]
    return {'x0': out['x0'][s], 'lr': out['lr'][s], 'log_w': out['log_w'][q], 'draws': dq,
            'ess': torch.tensor(out['ess'][q], dtype=torch.float64), 'n_res': torch.tensor(out['n_resample'][q]),
            'n_fam': torch.tensor([out['n_fam'][u][q] for u in sorted(out['n_fam'])], dtype=torch.float64)}


BRIDGE_TOL = 1e-5  # float32 rounding of the two formulas on states of order 1


def bridge_step(diff, K=64, seed=0):
    """{t: max |bridge(s' = t - 1) - base step|} along one base chain."""
    g = torch.Generator('cuda').manual_seed(seed)
    n = diff.n_steps
    x = diff.prior(K, g)
    out = {}
    with torch.no_grad():
        for j in range(n - 1):
            mu, eps, x0c = diff.mean(x, j)
            e = torch.randn(x.shape, generator=g, device='cuda')
            if 1 <= j <= n - 2:
                c_z, c_x, v = bridge_coef(diff.abar[j], diff.abar[j + 1])
                xb = c_z * diff.x0_hat(x, eps, j).clamp(-1, 1) + c_x * x + math.sqrt(v) * e
                out[n - j] = float((xb - (mu + diff.sigma(j) * e)).abs().max())
            x = mu + diff.sigma(j) * e
    return out


def same(a, b):
    return {k: bool(torch.equal(a[k].cpu(), b[k].cpu())) for k in a}


def main():
    ap = argparse.ArgumentParser()
    for k in ('ckpt', 'tfg', 'clf-path', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--clf-kind', default='edadaltocg')
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--cfg', default='all-fwd')
    ap.add_argument('--cls', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    use_tf32()
    diff = TFGDiffusion(a.model, a.ckpt, a.tfg, a.steps, 'cuda')
    clf = Classifier(a.model, a.clf_kind, a.clf_path, a.tfg, a.preprocess, 'cuda')
    u = plan.unit(1, 'das', a.cls, plan.K, a.cfg, a.seed)
    K, R = u['K'], u['R']
    res = {'unit': u, 'bridge_vs_step_maxabs': bridge_step(diff)}
    base, nos = run(diff, clf, u, 'base'), run(diff, clf, u, f'{a.cfg}@noscore')
    eq = [same(per_run(base, q, K), per_run(nos, q, K)) for q in range(R)]
    ev = [(e['state'], e['runs']) for e in base['events']] == [(e['state'], e['runs']) for e in nos['events']]
    res['noscore'] = {'all_equal': all(all(v.values()) for v in eq) and base['nfe'] == nos['nfe'] and ev,
                      'nfe': [base['nfe'], nos['nfe']], 'events_equal': ev, 'n_event_groups': len(base['events']),
                      'per_run_unequal': {q: [k for k, v in e.items() if not v] for q, e in enumerate(eq)
                                          if not all(e.values())}}
    ref, per = run(diff, clf, u, a.cfg), run(diff, clf, u, f'{a.cfg}@perturb0')
    eq = [same(per_run(ref, q, K), per_run(per, q, K)) for q in range(R)]
    res['perturb0'] = {'others_equal': all(all(e.values()) for e in eq[1:]),
                       'run0_differs': not all(eq[0].values()), 'run0_equal_fields': eq[0],
                       'per_run_unequal': {q: [k for k, v in e.items() if not v] for q, e in enumerate(eq)
                                           if q and not all(e.values())},
                       'score_events': sum(e['runs'] for e in ref['events'] if e.get('score')),
                       'run0_x0_maxdiff': float((ref['x0'][:K] - per['x0'][:K]).abs().max())}
    br = list(res['bridge_vs_step_maxabs'].values())
    res['bridge_ok'] = all(math.isfinite(v) and v < BRIDGE_TOL for v in br)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'check_{a.cfg}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    ok = (res['noscore']['all_equal'] and res['perturb0']['others_equal'] and res['perturb0']['run0_differs']
          and res['bridge_ok'])
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
