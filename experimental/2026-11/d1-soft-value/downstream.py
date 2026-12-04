"""Guided sampling with each estimator and the downstream metrics (EXPERIMENT_PLAN 块 7, 实验设定 §5.2).

sample  x_prev = mu + sigma^2 s g_hat(x) + sigma z (the twisted proposal of 大纲 §1 for s = --scale = 1)
        at the steps whose timestep exceeds --guide-t-min, base steps elsewhere; g_hat from --config in
        {zero, lidar, lidar_2n, concatenated, bar_mixture, weighted_average, kappa_mix, bar_mix_eta, bar_pow_eta,
        plug_in}, where kappa_mix is --kappa A–b (base subset) + (1 - --kappa) B–c (tilt pool), and bar_mix_eta /
        bar_pow_eta are the union-pool estimator with the mixture / power source family of the tilt pool
        (estimators.mixture_log_prior / power_log_prior), its (eta, log Z) read from --eta-fit under --eta-key
        (eta_fit.py output). --force-eta and --force-log-z (a number or 'bar' for the BAR log Z_hat) override
        the fitted values for the endpoint checks. kappa_mix with --eta-fit (or --force-eta) reweights the tilt pool
        in B–c by the fitted source family of --eta-family (power: eta; mixture: eta and log Z, estimators.kappa_mix);
        without either it is B–c (eta = 1).
        --tilt-mass smc takes the tilt pool as a weighted measure with the normalised masses m = softmax(log_w) stored
        with SMC endpoints (smc_pool.py): kappa_mix multiplies both B–c weight sets by m, and bar_mixture uses the union
        masses 1 / (2N) (base) and m / 2 (tilt) in the weights and in the BAR fixed point (estimators.bar_log_z_mass).
        --force-uniform-mass runs that path with m = 1 / N (check against the equal-mass path).
        Pools: the base pool, or its subset of --pool-n samples (generate.subset_index with --pool-seed;
        lidar_2n uses the 2 --pool-n subset that contains it), and the whole tilt pool. Runs that share
        --seed share the initial and step noise. Writes uint8 images, log p(y | x0) under the guidance
        classifier, and the arguments (including --tag and --rep) in meta.
eval    per sample file: held-out ConvNeXt accuracy for class y (main metric, with a 95% interval and the
        per-sample correctness for paired comparisons), FID-2048 against the class's CIFAR-10 train + test
        images (TFG's reference set), LPIPS (AlexNet) mean pairwise distance over random pairs, the
        guidance-classifier log p(y | x0) mean with a 95% interval, and, for pool-guided files, the RMS
        pixel distance of each sample to its nearest pool image (median and 5% quantile), also for the
        unguided file of the same class and --rep against the same pool.
        With --target-ref (base-chain shards, unguided), the target pi*_0 ∝ p_theta,0 exp(lambda r) is
        represented by those samples with self-normalised weights exp(lambda r): its FID-2048 statistics
        (weighted mean and covariance), held-out accuracy and E[lambda r], so each file also gets its FID
        to pi*_0 and its log p deviation from pi*_0.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import estimators as est
from eval_offline import plug_in, pool_from
from generate import subset_index
from image_models import REPO, Classifier, TFGDiffusion, use_tf32

ETA_CONFIGS = {'bar_mix_eta': ('mix', est.mixture_log_prior), 'bar_pow_eta': ('pow', est.power_log_prior)}
POOL_CONFIGS = ('lidar', 'lidar_2n', 'concatenated', 'bar_mixture', 'weighted_average', 'kappa_mix', *ETA_CONFIGS)
TILT_CONFIGS = ('concatenated', 'bar_mixture', 'weighted_average', 'kappa_mix', *ETA_CONFIGS)
UNION_CONFIGS = ('concatenated', 'bar_mixture', 'weighted_average', *ETA_CONFIGS)


def pool_tensors(args, dev):
    """(base z, base log R) used by the config, and the tilt pool (None for A–b configs)."""
    zb, lrb = pool_from(args['base'], args['target'], args['lam'], dev)
    if args.get('pool_n') is not None:
        n = args['pool_n'] * (2 if args['config'] == 'lidar_2n' else 1)
        idx = subset_index(zb.shape[0], n, args['pool_seed']).to(dev)
        zb, lrb = zb[idx], lrb[idx]
    zt = lrt = None
    if args['config'] in TILT_CONFIGS:
        zt, lrt = pool_from(args['tilt'], args['target'], args['lam'], dev)
    return zb, lrb, zt, lrt


def tilt_log_mass(args, n_tilt, dev):
    """log m [N_tilt] of the tilt atoms for --tilt-mass smc (None otherwise)."""
    if args.get('tilt_mass') != 'smc':
        return None
    if args.get('force_uniform_mass'):
        return torch.full((n_tilt,), -math.log(n_tilt), device=dev)
    lw = torch.cat([torch.load(p, map_location='cpu')['log_w'] for p in args['tilt']]).double()
    return torch.log_softmax(lw, 0).float().to(dev)


def source_prior(args, pools):
    """(log prior [N] of the eta-family config, eta, log Z) from the fit file or the forced values."""
    family, fn = ETA_CONFIGS[args.config]
    fit = json.loads(Path(args.eta_fit).read_text())[args.eta_key][family] if args.eta_fit else {}
    eta = fit['eta'] if args.force_eta is None else args.force_eta
    log_z = fit.get('log_z') if args.force_log_z is None else (pools.log_z if args.force_log_z == 'bar' else float(args.force_log_z))
    return fn(pools.log_r, pools.alpha, eta, log_z), eta, log_z


def sample(args):
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    zb = lrb = pools = lmt = None
    if args.config in POOL_CONFIGS:
        zb, lrb, zt, lrt = pool_tensors(vars(args), dev)
        lmt = tilt_log_mass(vars(args), 0 if zt is None else zt.shape[0], dev)
        if args.config in UNION_CONFIGS:
            pools = est.Pools.build(zb, lrb, zt, lrt, solve_bar=lmt is None)
    union_prior = None
    if lmt is not None and args.config == 'bar_mixture':
        log_mu = est.union_log_mass(pools.n_base, lmt)
        args.mass_log_z = est.bar_log_z_mass(pools.log_r, log_mu, pools.alpha)
        union_prior = log_mu + est.balance_log_prior(pools.log_r, pools.alpha, args.mass_log_z)
        print(json.dumps({'mass_bar_log_z': args.mass_log_z}), flush=True)
    src_lp, kappa_eta, kappa_log_z = None, 1.0, None
    if args.config == 'kappa_mix' and (args.eta_fit or args.force_eta is not None):
        fam = {'power': 'pow', 'mixture': 'mix'}[args.eta_family]
        fit = json.loads(Path(args.eta_fit).read_text())[args.eta_key][fam] if args.eta_fit else {}
        kappa_eta = fit['eta'] if args.force_eta is None else args.force_eta
        if args.eta_family == 'mixture':
            kappa_log_z = (fit.get('log_z') if args.force_log_z is None else
                           est.bar_log_z(lrb, lrt) if args.force_log_z == 'bar' else float(args.force_log_z))
        args.eta_used, args.log_z_used = kappa_eta, kappa_log_z
        print(json.dumps({'eta_family': args.eta_family, 'eta': kappa_eta, 'log_z': kappa_log_z}), flush=True)
    if args.config in ETA_CONFIGS:
        src_lp, eta, log_z = source_prior(args, pools)
        args.eta_used, args.log_z_used, args.bar_log_z = eta, log_z, pools.log_z
        print(json.dumps({'eta': eta, 'log_z': log_z, 'bar_log_z': pools.log_z}), flush=True)
    gen = torch.Generator(dev).manual_seed(args.seed * 100_003 + args.shard)
    imgs, lps = [], []
    t0 = time.time()
    for b0 in range(0, args.n, args.batch):
        x = diff.prior(min(args.batch, args.n - b0), gen)
        for i in range(diff.n_steps):
            shift = None
            if args.config != 'zero' and diff.ts[i] > args.guide_t_min:
                if args.config == 'plug_in':
                    shift = torch.cat([plug_in(diff, clf, x[c:c + args.grad_batch].flatten(1), i, args.target, args.lam,
                                               diff.shape) for c in range(0, x.shape[0], args.grad_batch)]).view_as(x)
                else:
                    with torch.no_grad():
                        xf = x.flatten(1)
                        if args.config in ('lidar', 'lidar_2n'):
                            g = est.pool_gradient(xf, zb, lrb, diff.abar[i])[0]
                        elif args.config == 'concatenated':
                            g = est.pool_gradient(xf, pools.z, pools.log_r, diff.abar[i])[0]
                        elif args.config == 'kappa_mix':
                            g = est.kappa_mix(xf, zb, lrb, zt, lrt, diff.abar[i], args.kappa, kappa_eta,
                                              args.eta_family, kappa_log_z, lmt)
                        elif union_prior is not None:
                            g = est.pool_gradient(xf, pools.z, pools.log_r, diff.abar[i], log_prior=union_prior)[0]
                        elif args.config in ETA_CONFIGS:
                            g = est.pool_gradient(xf, pools.z, pools.log_r, diff.abar[i], log_prior=src_lp)[0]
                        elif args.config == 'weighted_average':
                            g = est.estimate_all(xf, pools, diff.abar[i])[0]['weighted_average']
                        else:
                            g = est.estimate_core(xf, pools, diff.abar[i])['g_mix']
                        shift = g.view_as(x)
                if shift is not None:
                    shift = args.scale * shift
            with torch.no_grad():
                mu, _, _ = diff.mean(x, i)
                x = diff.step(mu, i, gen, shift)
        with torch.no_grad():
            lps.append(args.lam * clf.logp(x)[:, args.target].cpu())
        imgs.append(((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu())
        print(f'{b0 + x.shape[0]}/{args.n} {time.time() - t0:.0f} s', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out / f'samples_{args.config}_c{args.target}_{args.tag}.pt'
    torch.save({'images': torch.cat(imgs), 'log_r': torch.cat(lps), 'meta': {'args': vars(args), 'seconds': time.time() - t0}}, name)
    print(json.dumps({'saved': str(name)}))


def real_class_images(data_path, c):
    import torchvision
    xs = []
    for train in (True, False):
        ds = torchvision.datasets.CIFAR10(root=data_path, train=train, download=False)
        xs.append(ds.data[np.asarray(ds.targets) == c])
    return torch.from_numpy(np.concatenate(xs)).permute(0, 3, 1, 2).contiguous()


def nn_rms(imgs_u8, pool, dev):
    """RMS pixel distance (images in [-1, 1]) from each image to its nearest pool image, [n]."""
    x = imgs_u8.to(dev).float().flatten(1) / 127.5 - 1
    p_sq = (pool * pool).sum(-1)
    out = []
    for b in range(0, len(x), 512):
        xb = x[b:b + 512]
        d2 = (xb * xb).sum(-1, keepdim=True) + p_sq[None] - 2 * xb @ pool.T
        out.append((d2.min(-1).values.clamp_min(0) / x.shape[1]).sqrt().cpu())
    return torch.cat(out).double()


def target_reference(paths, c, lam, inception, held, held_proc, processed_batches, inception_features, dev):
    """pi*_0 represented by unguided samples with weights exp(lambda r): (mean, cov, accuracy, E[lambda r], ESS)."""
    parts = [torch.load(p, map_location='cpu') for p in paths]
    z = torch.cat([q['z'] for q in parts]).float()
    lr = lam * torch.cat([q['logp'][:, c] for q in parts]).double()
    w = torch.softmax(lr, 0).numpy()
    imgs = ((z.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    f = inception_features(imgs, inception, dev)
    mu = (w[:, None] * f).sum(0)
    cov = ((f - mu) * w[:, None]).T @ (f - mu)
    with torch.no_grad():
        correct = torch.cat([held(pixel_values=px.to(dev)).logits.argmax(-1).cpu() == c
                             for px in processed_batches(imgs, held_proc)]).double().numpy()
    return {'mu': mu, 'cov': cov, 'acc': float((w * correct).sum()), 'log_r': float((w * lr.numpy()).sum()),
            'ess': float(1 / (w * w).sum()), 'n': len(w)}


def evaluate(args):
    sys.path.insert(0, str(REPO))
    import lpips
    from eval.eval_cifar import inception_features, processed_batches
    from pytorch_fid.fid_score import calculate_frechet_distance
    from pytorch_fid.inception import InceptionV3
    from transformers import ConvNextForImageClassification, ConvNextImageProcessor
    use_tf32()
    dev = 'cuda'
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    held_proc = ConvNextImageProcessor.from_pretrained(args.heldout_model)
    held = ConvNextForImageClassification.from_pretrained(args.heldout_model).to(dev).eval()
    lp_net = lpips.LPIPS(net='alex', verbose=False).to(dev).eval()
    files = [(p, torch.load(p, map_location='cpu')) for p in args.samples]
    unguided = {(d['meta']['args']['target'], d['meta']['args'].get('rep')): d['images']
                for _, d in files if d['meta']['args']['config'] == 'zero'}
    rows, real_stats, target = [], {}, {}
    for p, d in files:
        a = d['meta']['args']
        c, imgs, log_r = a['target'], d['images'], d['log_r'].double()
        if c not in real_stats:
            f = inception_features(real_class_images(args.data_path, c), inception, dev)
            real_stats[c] = (f.mean(0), np.cov(f, rowvar=False))
        if args.target_ref and c not in target:
            target[c] = target_reference(args.target_ref, c, a['lam'], inception, held, held_proc,
                                         processed_batches, inception_features, dev)
            print(json.dumps({'target_ref_class': c, **{k: v for k, v in target[c].items() if k not in ('mu', 'cov')}}), flush=True)
        f = inception_features(imgs, inception, dev)
        fid = float(calculate_frechet_distance(*real_stats[c], f.mean(0), np.cov(f, rowvar=False)))
        tgt = {}
        if c in target:
            tgt = {'fid_target': float(calculate_frechet_distance(target[c]['mu'], target[c]['cov'], f.mean(0), np.cov(f, rowvar=False))),
                   'target_acc': target[c]['acc'], 'target_log_r': target[c]['log_r'], 'target_ess': target[c]['ess'],
                   'log_r_dev': float(log_r.mean()) - target[c]['log_r']}
        with torch.no_grad():
            correct = torch.cat([held(pixel_values=px.to(dev)).logits.argmax(-1).cpu() == c
                                 for px in processed_batches(imgs, held_proc)]).double()
            acc, acc_se = float(correct.mean()), float(correct.std() / np.sqrt(len(correct)))
            g = torch.Generator().manual_seed(0)
            i, j = torch.randint(0, len(imgs), (2, args.lpips_pairs), generator=g)
            keep = i != j
            i, j = i[keep], j[keep]
            dist = torch.cat([lp_net(imgs[i[b:b + 500]].to(dev).float() / 127.5 - 1,
                                     imgs[j[b:b + 500]].to(dev).float() / 127.5 - 1).flatten().cpu()
                              for b in range(0, len(i), 500)]).double()
            nn = {}
            if a['config'] in POOL_CONFIGS:
                zb, _, zt, _ = pool_tensors(a, dev)
                pool = zb if zt is None else torch.cat([zb, zt])
                own = nn_rms(imgs, pool, dev)
                nn = {'nn_rms_median': float(own.median()), 'nn_rms_q05': float(own.quantile(0.05))}
                ref = unguided.get((c, a.get('rep')))
                if ref is not None:
                    r_ = nn_rms(ref, pool, dev)
                    nn.update({'nn_rms_median_unguided': float(r_.median()), 'nn_rms_q05_unguided': float(r_.quantile(0.05))})
        se = float(log_r.std() / np.sqrt(len(log_r)))
        rows.append({'file': Path(p).name, 'config': a['config'], 'class': c, 'tag': a.get('tag'), 'rep': a.get('rep'),
                     'pool_n': a.get('pool_n'), 'guide_t_min': a.get('guide_t_min'), 'n': len(imgs),
                     'heldout_acc': acc, 'heldout_acc_ci': [acc - 1.96 * acc_se, acc + 1.96 * acc_se],
                     'heldout_correct': correct.int().tolist(), 'fid': fid, 'lpips_div': float(dist.mean()),
                     'log_r_mean': float(log_r.mean()),
                     'log_r_ci': [float(log_r.mean()) - 1.96 * se, float(log_r.mean()) + 1.96 * se],
                     'scale': a.get('scale', 1.0), 'kappa': a.get('kappa'), 'eta_key': a.get('eta_key'), 'eta': a.get('eta_used'),
                     'log_z_src': a.get('log_z_used'), 'eta_family': a.get('eta_family'), 'tilt_mass': a.get('tilt_mass'),
                     'mass_bar_log_z': a.get('mass_log_z'), **nn, **tgt})
        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'heldout_correct'}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['sample', 'eval'])
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt')
    ap.add_argument('--tfg')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--clf-kind')
    ap.add_argument('--clf-path')
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--config', choices=['zero', 'lidar', 'lidar_2n', 'concatenated', 'bar_mixture',
                                         'weighted_average', 'kappa_mix', *ETA_CONFIGS, 'plug_in'])
    ap.add_argument('--base', nargs='*', default=[])
    ap.add_argument('--tilt', nargs='*', default=[])
    ap.add_argument('--pool-n', type=int, default=None)
    ap.add_argument('--pool-seed', type=int, default=0)
    ap.add_argument('--guide-t-min', type=int, default=-1, help='guide only at steps with timestep > this')
    ap.add_argument('--target', type=int)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--scale', type=float, default=1.0, help='coefficient s on the guidance term')
    ap.add_argument('--kappa', type=float, default=None, help='constant weight of A–b in kappa_mix')
    ap.add_argument('--eta-fit', default=None, help='eta_fit.py parameter file (bar_mix_eta, bar_pow_eta; --eta-family fit for kappa_mix)')
    ap.add_argument('--eta-family', choices=['power', 'mixture'], default='power', help='tilt-pool source family of kappa_mix')
    ap.add_argument('--eta-key', default=None, help='pool key in --eta-fit, c{class}_n{N}_r{r}_{old|new}')
    ap.add_argument('--force-eta', type=float, default=None)
    ap.add_argument('--force-log-z', default=None, help="a number, or 'bar' for the BAR log Z_hat")
    ap.add_argument('--tilt-mass', choices=['equal', 'smc'], default='equal', help='atom masses of the tilt pool')
    ap.add_argument('--force-uniform-mass', action='store_true')
    ap.add_argument('--target-ref', nargs='*', default=[], help='unguided base shards representing pi*_0 by weights (eval)')
    ap.add_argument('--n', type=int)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--grad-batch', type=int, default=256)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--tag', default='s0')
    ap.add_argument('--rep', type=int, default=None)
    ap.add_argument('--samples', nargs='*', default=[])
    ap.add_argument('--data-path')
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--lpips-pairs', type=int, default=2000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sample(args) if args.mode == 'sample' else evaluate(args)


if __name__ == '__main__':
    main()
