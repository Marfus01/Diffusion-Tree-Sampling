"""Shared pilot pool (resampling 前的 lookahead 估值 §3.3) at the units of a landscape.py run, without its MC branches.

The trajectories and the L-step pilots of landscape.py are regenerated from the same generators (same draws in the
same order); their Tweedie and pilot log psi are compared with the stored ones. Further pilots, one per parent and
generator 'pilot_long', run from t = 49 with ends t' in {29, 19, 9} and from t = 39 with ends t' in {19, 9} (one
continuation per parent, read at every end).
At a unit (class, t) and end t', with the S parents x^i (equal weights), pilot ends Z_j and psi_j = p(c | x0c(Z_j)) at t',
  H_i = sum_j psi_j q_ij / sum_j q_ij,  q_ij = N(x^i; sqrt(abar_t / abar_t') Z_j, (1 - abar_t / abar_t') I),
over the S pilots of the same unit (own pilot j = i included); also the Kish ESS of q_i., the share q_ii / sum_j q_ij,
and H_i with j = i left out.
Output: landscape_pool_c<c>.npz with, per pair key 't<t>_<tp>', log H, log H_loo, ESS, own share and the own pilot's
log psi [S]; landscape_pool_c<c>.json with the replay checks.
Usage: python landscape_pool.py <L2 model args> --target c --src <landscape run dir> --out <dir>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
from estimators import kernel_logits
from image_models import Classifier, TFGDiffusion, use_tf32
from landscape import Base, generators, trajectories

LONG = {49: (29, 19, 9), 39: (19, 9)}


def pool_estimate(x, z, log_psi, a):
    """log H, log H_loo, ESS, own share [S] for parents x [S, d], pilot ends z [S, d] (row i is parent i's pilot)."""
    lg = kernel_logits(x.double(), z.double(), a)
    w = torch.softmax(lg, -1)
    eye = torch.eye(lg.shape[0], dtype=torch.bool, device=lg.device)
    loo = lg.masked_fill(eye, float('-inf'))
    return (torch.logsumexp(lg + log_psi, -1) - torch.logsumexp(lg, -1),
            torch.logsumexp(loo + log_psi, -1) - torch.logsumexp(loo, -1),
            1 / (w * w).sum(-1), w.diagonal())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev, c = 'cuda', args.target
    src = json.loads((Path(args.src) / f'landscape_c{c}.json').read_text())['args']
    old = np.load(Path(args.src) / f'landscape_c{c}.npz')
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    base = Base(diff, clf, c, args.batch)
    n, S = diff.n_steps, src['n_states']
    ts = [int(t) for t in src['ts'].split(',')]
    pilots = [int(L) for L in src['pilots'].split(',')]
    gens = generators(src['seed'], c, dev)
    t0 = time.time()
    keep = trajectories(base, S, [n - t for t in ts], gens['traj'])
    rec, check = {}, {'tweedie_max_abs': 0.0, 'pilot_max_abs': 0.0}
    for ti, t in enumerate(ts):
        j = n - t
        xj, mu, _, x0c = keep[j]
        check['tweedie_max_abs'] = max(check['tweedie_max_abs'],
                                       float((base.logp(x0c).cpu() - torch.from_numpy(old['tweedie'][ti])).abs().max()))
        ends = {}
        for L in pilots:
            if j + L <= n - 1:
                ends[t - L] = base.walk(mu, j, [j + L], gens['pilot'])[j + L]
        for L in pilots:
            if t - L in ends:
                lp = base.logp(ends[t - L][1])
                d = float((lp.cpu() - torch.from_numpy(old[f'pilot{L}'][ti])).abs().max())
                check['pilot_max_abs'] = max(check['pilot_max_abs'], d)
        if t in LONG:
            walk = base.walk(mu, j, [n - tp for tp in LONG[t]], gens['pilot_long'])
            ends |= {tp: walk[n - tp] for tp in LONG[t]}
        for tp, (z, zx0c) in ends.items():
            lp = base.logp(zx0c)
            h, h_loo, ess, own = pool_estimate(xj, z, lp, diff.abar[j] / diff.abar[n - tp])
            for k, v in (('logH', h), ('logH_loo', h_loo), ('ess', ess), ('own_share', own), ('own_logpsi', lp)):
                rec[f't{t}_{tp}_{k}'] = v.cpu().numpy()
            print(json.dumps({'class': c, 't': t, 'tp': tp, 'ess_median': float(ess.median()),
                              'own_share_median': float(own.median())}), flush=True)
    check |= {'seconds': time.time() - t0, 'passes': base.passes, 'src_args': src}
    print(json.dumps({'class': c} | {k: v for k, v in check.items() if k != 'src_args'}), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'landscape_pool_c{c}.npz', **rec)
    (out / f'landscape_pool_c{c}.json').write_text(json.dumps(check, indent=1))


if __name__ == '__main__':
    main()
