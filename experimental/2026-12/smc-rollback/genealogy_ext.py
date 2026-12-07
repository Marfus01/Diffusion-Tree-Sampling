"""Longer pilot horizons for a genealogy.py run: t' = s - 16 (when >= 1) and t' = 0 at every capture time s.

The SMC runs and the reference pools are replayed from the generators of genealogy.py (same seeds, same draws in the
same order); the replayed split ages must equal the stored ones, and the squared distances and log-weights are
compared with the stored ones. From every captured particle one new base continuation (generator key + PILOT_OFFSET,
key the run's genealogy.py key) is read at both ends. t' = 0 is the full rollout: Z = x_0 = x0c(X[n-1]) (the last step
has sigma = 0) and a^2 = abar_s. Kernels as genealogy.py: rel_ij = log q_ij - log q_ii.
Output next to the genealogy.py files: gen_<g>_c<c>_seed<r>_ext.npz and ref_c<c>_seed<r>_ext.npz with s<s>_<t'>_rel;
ext_replay.json with the replay checks, passes and timings.
Usage: python genealogy_ext.py <L2 model args> --root <genealogy run dir> [--mid 16]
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
from image_models import Classifier, TFGDiffusion, use_tf32
from landscape import Base, trajectories
from schedule_diag import das_beta
from wave1 import Model

PILOT_OFFSET = 104_729


def kernels_ext(base, x, mu, j_s, tps, gen):
    """{t': rel [K, K] float32} for t' >= 0, one pilot per row of x read at every t'."""
    diff, n = base.diff, base.diff.n_steps
    state = {tp: n - max(tp, 1) for tp in tps}
    ends = base.walk(mu, j_s, sorted(set(state.values())), gen)
    out = {}
    for tp in tps:
        y, x0c = ends[state[tp]]
        z, a2 = (x0c, diff.abar[j_s]) if tp == 0 else (y, diff.abar[j_s] / diff.abar[n - tp])
        lg = kernel_logits(x.double(), z.double(), a2)
        out[tp] = (lg - lg.diagonal()[:, None]).float().cpu().numpy()
    return out


def rel_diff(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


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
    ap.add_argument('--root', required=True)
    ap.add_argument('--mid', type=int, default=16)
    ap.add_argument('--batch', type=int, default=2048)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    root = Path(args.root)
    infos = [json.loads(p.read_text()) for p in sorted(root.glob('gen_*_c*_seed*.json'))]
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    n, K = diff.n_steps, infos[0]['K']
    ss = [q['s'] for q in infos[0]['per_s']]
    js = [n - s for s in ss]
    tps = {s: ([s - args.mid] if s - args.mid >= 1 else []) + [0] for s in ss}
    report = {'tps': tps, 'runs': []}
    for c in sorted({i['class'] for i in infos}):
        base = Base(diff, clf, c, args.batch)
        for r in sorted({i['seed'] for i in infos if i['class'] == c}):
            t0, p0 = time.time(), base.passes
            key = r * 1_000_003 + K * 101 + c * 7 + 11
            keep = trajectories(base, K, js, torch.Generator(dev).manual_seed(key))
            old = np.load(root / f'ref_c{c}_seed{r}.npz')
            pgen = torch.Generator(dev).manual_seed(key + PILOT_OFFSET)
            rec, d2_diff = {}, 0.0
            for s, j in zip(ss, js):
                x, mu = keep[j][0], keep[j][1]
                d2_diff = max(d2_diff, rel_diff(sq_dist(x), old[f's{s}_d2']))
                for tp, rel in kernels_ext(base, x, mu, j, tps[s], pgen).items():
                    rec[f's{s}_{tp}_rel'] = rel
            np.savez_compressed(root / f'ref_c{c}_seed{r}_ext.npz', **rec)
            row = {'setting': 'ref', 'class': c, 'seed': r, 'd2_max_rel_diff': d2_diff,
                   'passes': base.passes - p0, 'seconds': round(time.time() - t0, 1)}
            report['runs'].append(row)
            print(json.dumps(row), flush=True)
            for info in (i for i in infos if i['class'] == c and i['seed'] == r):
                g = info['sampler']
                t0, p0 = time.time(), base.passes
                model = Model(diff, clf, c, args.lam, das_beta(n, plan.GROUPS[g]), args.batch)
                key = plan.seed_key({'seed': r, 'K': K, 'cls': c, 'group': g})
                assert key == info['key']
                cap, anc, events = smc(model, K, key, set(js))
                old = np.load(root / f'gen_{g}_c{c}_seed{r}.npz')
                pgen = torch.Generator(dev).manual_seed(key + PILOT_OFFSET)
                rec, age_ok, d2_diff, lw_diff = {}, True, 0.0, 0.0
                for s, j in zip(ss, js):
                    p = cap[j]
                    age = np.where(p['M'] >= 0, j - p['M'], -1).astype(np.int16)
                    np.fill_diagonal(age, 0)
                    age_ok &= bool((age == old[f's{s}_age']).all())
                    d2_diff = max(d2_diff, rel_diff(sq_dist(p['x']), old[f's{s}_d2']))
                    lw_diff = max(lw_diff, float(np.abs(p['logw'] - old[f's{s}_logw']).max()))
                    for tp, rel in kernels_ext(base, p['x'], p['mu'], j, tps[s], pgen).items():
                        rec[f's{s}_{tp}_rel'] = rel
                np.savez_compressed(root / f'gen_{g}_c{c}_seed{r}_ext.npz', **rec)
                row = {'setting': g, 'class': c, 'seed': r, 'events_equal': [e['j'] for e in events] ==
                       [e['j'] for e in info['events']], 'age_equal': age_ok, 'd2_max_rel_diff': d2_diff,
                       'logw_max_abs_diff': lw_diff, 'nfe_chain': model.nfe, 'passes': base.passes - p0,
                       'seconds': round(time.time() - t0, 1)}
                report['runs'].append(row)
                print(json.dumps(row), flush=True)
    (root / 'ext_replay.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
