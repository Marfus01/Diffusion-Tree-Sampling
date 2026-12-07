"""Potentials of a genealogy.py run for the shared-pool estimate of resampling 前的 lookahead 估值 §3.3,
  H_i = sum_j wt_ij psi_t'(Z_j),  wt_ij = a_j q_ij / sum_l a_l q_il,  a_j = W_s^j / psi_s(x_s^j).

The SMC runs, the reference pools and both pilot sets (genealogy.py: generator key + 2, horizons of its per_s 'tps';
genealogy_ext.py: key + PILOT_OFFSET, horizons of ext_replay.json) are replayed from the generators of those scripts,
with the same walk depths in the same order, so every pilot endpoint Z_j is the stored one. Replay checks against
--prev: event states, split ages, ||x - x'||^2, log W and the kernels rel_ij = log q_ij - log q_ii of every horizon.
Each pilot's potential uses its own denoiser call at the endpoint: log p(c | x0c(Z)), and at t' = 0 log p(c | x_0)
with x_0 = x0c(X[n-1]) (so t' = 1 and t' = 0 read the same classifier value). The sampler's potential at t' is
beta_t' lambda log p for t' >= 1 (beta from schedule_diag.das_beta, 1 for FK) and lambda log p at t' = 0.
Output in --out, per setting: w_<g>_c<c>_seed<r>.npz with s<s>_logw (log W_s, normalised, float64 [K]),
s<s>_logpsi (log psi_s(x_s) of the chain), s<s>_age (int16 [K, K]), s<s>_<t'>_rel (float32 [K, K]) and
s<s>_<t'>_logp (log p(c | x0c(Z_j)), float64 [K]); w_ref_c<c>_seed<r>.npz with s<s>_<t'>_rel and s<s>_<t'>_logp (equal
weights, a_j constant); weights_replay.json with the horizons, beta per sampler, lambda, the replay checks and timings.
Usage: python genealogy_weights.py <L2 model args> --prev <genealogy run dir> --out <dir> [--classes 1,3 --seeds 0,1,2]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
import wave1_plan as plan
from estimators import kernel_logits
from genealogy import smc, sq_dist
from genealogy_ext import PILOT_OFFSET, rel_diff
from image_models import Classifier, TFGDiffusion, use_tf32
from landscape import Base, trajectories
from schedule_diag import das_beta
from wave1 import Model


def pilots(base, x, mu, j_s, tps, gen):
    """{t': (rel [K, K] float32, log p(c | x0c(Z)) [K] float64)}, one base continuation per row of x read at every t'.
    Walk depth max over t' of n - max(t', 1), as genealogy.py (all t' >= 1) and genealogy_ext.py."""
    diff, n = base.diff, base.diff.n_steps
    state = {tp: n - max(tp, 1) for tp in tps}
    ends = base.walk(mu, j_s, sorted(set(state.values())), gen)
    logp = {k: base.logp(v[1]) for k, v in ends.items()}
    out = {}
    for tp in tps:
        y, x0c = ends[state[tp]]
        z, a2 = (x0c, diff.abar[j_s]) if tp == 0 else (y, diff.abar[j_s] / diff.abar[n - tp])
        lg = kernel_logits(x.double(), z.double(), a2)
        out[tp] = ((lg - lg.diagonal()[:, None]).float().cpu().numpy(), logp[state[tp]].cpu().numpy())
    return out


def replay_pilots(base, x, mu, j, s, tps_main, tps_ext, gmain, gext, old, old_ext, rec):
    """Both pilot sets at capture time s into rec; returns the max abs diff of rel against the stored kernels."""
    diff = 0.0
    for tps, gen, ref in ((tps_main, gmain, old), (tps_ext, gext, old_ext)):
        for tp, (rel, logp) in pilots(base, x, mu, j, tps, gen).items():
            diff = max(diff, float(np.abs(rel - ref[f's{s}_{tp}_rel']).max()))
            rec[f's{s}_{tp}_rel'] = rel
            rec[f's{s}_{tp}_logp'] = logp
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--classes', default='1,3')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--batch', type=int, default=2048)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    prev, out = Path(args.prev), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = [int(v) for v in args.classes.split(',')]
    seeds = [int(v) for v in args.seeds.split(',')]
    infos = [json.loads(p.read_text()) for p in sorted(prev.glob('gen_*_c*_seed*.json'))]
    infos = [i for i in infos if i['class'] in classes and i['seed'] in seeds]
    ext = json.loads((prev / 'ext_replay.json').read_text())
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    n, K = diff.n_steps, infos[0]['K']
    ss = [q['s'] for q in infos[0]['per_s']]
    js = [n - s for s in ss]
    tps_main = {q['s']: q['tps'] for q in infos[0]['per_s']}
    tps_ext = {int(s): v for s, v in ext['tps'].items()}
    betas = {g: das_beta(n, plan.GROUPS[g]) for g in plan.GROUPS}
    report = {'K': K, 'n': n, 'lam': args.lam, 'ss': ss, 'tps_main': tps_main, 'tps_ext': tps_ext, 'beta': betas,
              'runs': []}
    for c in classes:
        base = Base(diff, clf, c, args.batch)
        for r in seeds:
            t0, p0 = time.time(), base.passes
            key = r * 1_000_003 + K * 101 + c * 7 + 11
            keep = trajectories(base, K, js, torch.Generator(dev).manual_seed(key))
            old, old_ext = np.load(prev / f'ref_c{c}_seed{r}.npz'), np.load(prev / f'ref_c{c}_seed{r}_ext.npz')
            gmain = torch.Generator(dev).manual_seed(key + 2)
            gext = torch.Generator(dev).manual_seed(key + PILOT_OFFSET)
            rec, d2_diff, rel_max = {}, 0.0, 0.0
            for s, j in zip(ss, js):
                x, mu = keep[j][0], keep[j][1]
                d2_diff = max(d2_diff, rel_diff(sq_dist(x), old[f's{s}_d2']))
                rel_max = max(rel_max, replay_pilots(base, x, mu, j, s, tps_main[s], tps_ext[s], gmain, gext,
                                                     old, old_ext, rec))
            np.savez_compressed(out / f'w_ref_c{c}_seed{r}.npz', **rec)
            row = {'setting': 'ref', 'class': c, 'seed': r, 'd2_max_rel_diff': d2_diff, 'rel_max_abs_diff': rel_max,
                   'passes': base.passes - p0, 'seconds': round(time.time() - t0, 1)}
            report['runs'].append(row)
            print(json.dumps(row), flush=True)
            for info in (i for i in infos if i['class'] == c and i['seed'] == r):
                g = info['sampler']
                t0, p0 = time.time(), base.passes
                model = Model(diff, clf, c, args.lam, betas[g], args.batch)
                key = plan.seed_key({'seed': r, 'K': K, 'cls': c, 'group': g})
                assert key == info['key']
                cap, anc, events = smc(model, K, key, set(js))
                stem = f'gen_{g}_c{c}_seed{r}'
                old, old_ext = np.load(prev / f'{stem}.npz'), np.load(prev / f'{stem}_ext.npz')
                gmain = torch.Generator(dev).manual_seed(key + 2)
                gext = torch.Generator(dev).manual_seed(key + PILOT_OFFSET)
                rec, age_ok, d2_diff, lw_diff, rel_max = {}, True, 0.0, 0.0, 0.0
                for s, j in zip(ss, js):
                    p = cap[j]
                    age = np.where(p['M'] >= 0, j - p['M'], -1).astype(np.int16)
                    np.fill_diagonal(age, 0)
                    age_ok &= bool((age == old[f's{s}_age']).all())
                    d2_diff = max(d2_diff, rel_diff(sq_dist(p['x']), old[f's{s}_d2']))
                    lw_diff = max(lw_diff, float(np.abs(p['logw'] - old[f's{s}_logw']).max()))
                    rec |= {f's{s}_logw': p['logw'], f's{s}_logpsi': p['logpsi'], f's{s}_age': age}
                    rel_max = max(rel_max, replay_pilots(base, p['x'], p['mu'], j, s, tps_main[s], tps_ext[s],
                                                         gmain, gext, old, old_ext, rec))
                np.savez_compressed(out / f'w_{g}_c{c}_seed{r}.npz', **rec)
                row = {'setting': g, 'class': c, 'seed': r,
                       'events_equal': [e['j'] for e in events] == [e['j'] for e in info['events']],
                       'age_equal': age_ok, 'd2_max_rel_diff': d2_diff, 'logw_max_abs_diff': lw_diff,
                       'rel_max_abs_diff': rel_max, 'nfe_chain': model.nfe, 'passes': base.passes - p0,
                       'seconds': round(time.time() - t0, 1)}
                report['runs'].append(row)
                print(json.dumps(row), flush=True)
    (out / 'weights_replay.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
