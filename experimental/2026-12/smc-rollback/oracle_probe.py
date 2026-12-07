"""Sizing probe of the ranking upper bound (排序上界的端到端检验): U-Net throughput in the default precision (TF32)
and under bf16 autocast, agreement of the full-horizon pilot mean H between the two precisions, and the events and
NFE of the oracle config on a few runs.

1. Throughput: Model.eval on 2048 states at step 20, potential off, 3 warm-up and 10 timed passes per precision.
2. Agreement: 128 base-chain states (no resampling) at j in (11, 21, 31) per class; 32 rollouts each to x_0 with the
   same noise in both precisions; Spearman and mean |difference| of log H, and the split-half Spearman of log H.
3. Events: per group (fk, das) and class (1, 3), R runs of K = 16 with la-stay_L49n32 and with base, same seed key as
   the K = 16 seed-0 unit; event states, NFE ratio, wall time and the event diagnostics.
Usage: python oracle_probe.py <L2 model args> --out <dir> [--R 2] [--events-bf16 auto|on|off]
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

import lavr_plan as plan
from lavr import LASampler, lme, parse, spearman_rows, summary
from rollback_diag import Classifier, TFGDiffusion, use_tf32
from schedule_diag import das_beta
from wave1 import Model, block


def throughput(model, d, bf16):
    x = torch.randn((2048, d), device='cuda')
    for _ in range(3):
        model.eval(x, 20, potential=False, bf16=bf16)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        model.eval(x, 20, potential=False, bf16=bf16)
    torch.cuda.synchronize()
    return 2048 * 10 / (time.time() - t0)


def base_states(model, diff, n_states, j, gen):
    x = diff.prior(n_states, gen).flatten(1)
    mu, _ = model.eval(x, 0, potential=False)
    for i in range(j):
        x = mu + diff.sigma(i) * torch.randn(x.shape, generator=gen, device='cuda')
        mu, _ = model.eval(x, i + 1, potential=False)
    return x, mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, default=plan.N_STEPS)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--R', type=int, default=2)
    ap.add_argument('--events-bf16', default='auto', choices=('auto', 'on', 'off'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    use_tf32()
    diff = TFGDiffusion(a.model, a.ckpt, a.tfg, a.steps, 'cuda')
    clf = Classifier(a.model, a.clf_kind, a.clf_path, a.tfg, a.preprocess, 'cuda')
    n = diff.n_steps
    res = {'throughput': {}, 'agreement': [], 'events': []}
    m0 = Model(diff, clf, 1, a.lam, das_beta(n, 0.0))
    for bf in (False, True):
        res['throughput']['bf16' if bf else 'default'] = throughput(m0, diff.d, bf)
    print(json.dumps(res['throughput']), flush=True)
    for c in (1, 3):
        m = Model(diff, clf, c, a.lam, das_beta(n, 0.0))
        for j in (11, 21, 31):
            g = torch.Generator('cuda').manual_seed(1000 * c + j)
            _, mu = base_states(m, diff, 128, j, g)
            par = torch.arange(128, device='cuda').repeat_interleave(32)
            lj = torch.full((par.numel(),), j, device='cuda', dtype=torch.long)
            lh = {}
            for bf in (False, True):
                ng = torch.Generator('cuda').manual_seed(7 + j)
                _, _, lrz = block(m, mu[par], lj, n - 1, lambda i, s: torch.randn((s.numel(), diff.d), generator=ng,
                                                                                 device='cuda'), bf16=bf)
                lh[bf] = lrz.view(128, 32)
            h32, h16 = lme(lh[False], 1), lme(lh[True], 1)
            row = {'cls': c, 't': n - j, 'j': j,
                   'rho_prec': float(spearman_rows(h32[None], h16[None])[0]),
                   'mean_abs_dlogh': float((h32 - h16).abs().mean()),
                   'sd_logh': float(h32.std()),
                   'rho_halves': float(spearman_rows(lme(lh[False][:, :16], 1)[None], lme(lh[False][:, 16:], 1)[None])[0]),
                   'rho_halves_bf16': float(spearman_rows(lme(lh[True][:, :16], 1)[None], lme(lh[True][:, 16:], 1)[None])[0])}
            res['agreement'].append(row)
            print(json.dumps(row), flush=True)
    tp = res['throughput']
    ok_bf = (tp['bf16'] / tp['default'] > 1.3 and min(r['rho_prec'] for r in res['agreement']) > 0.97)
    use_bf = {'auto': ok_bf, 'on': True, 'off': False}[a.events_bf16]
    res['events_bf16'] = use_bf
    for g in ('fk', 'das'):
        for c in (1, 3):
            for cfg in ('base', 'la-stay_L49n32'):
                u = plan.unit(1, g, c, 16, cfg, 0)
                m = Model(diff, clf, c, a.lam, das_beta(n, plan.GROUPS[g]))
                smp = LASampler(m, parse(cfg), a.R, 16, plan.seed_key(u), 16, pilot_bf16=use_bf)
                torch.cuda.synchronize()
                t0 = time.time()
                o = smp.run()
                torch.cuda.synchronize()
                row = {'group': g, 'cls': c, 'cfg': cfg, 'R': a.R, 'seconds': time.time() - t0,
                       'nfe_ratio': m.nfe / a.R / (n * 16), 'events_per_run': sum(o['n_resample']) / a.R,
                       'ess_final_frac': sum(o['ess']) / len(o['ess']) / 16, 'moves': summary(o['events']),
                       'events': o['events']}
                res['events'].append(row)
                print(json.dumps({k: v for k, v in row.items() if k != 'events'}), flush=True)
                (out / 'probe.json').write_text(json.dumps(res, indent=1))
    (out / 'probe.json').write_text(json.dumps(res, indent=1))
    print('probe done', flush=True)


if __name__ == '__main__':
    main()
