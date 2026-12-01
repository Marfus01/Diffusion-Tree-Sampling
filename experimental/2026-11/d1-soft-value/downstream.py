"""Block 7: guided sampling with each estimator and the downstream metrics (EXPERIMENT_PLAN 块 7, 实验设定 §5.2).

sample  x_prev = mu + sigma^2 g_hat(x) + sigma z at every step (the twisted proposal of 大纲 §1, no
        extra coefficient), g_hat from --config in {zero, lidar, concatenated, bar_mixture, weighted_average,
        plug_in};
        pools as in eval_offline.py. Writes uint8 images and log p(y | x0) under the guidance classifier.
eval    per sample file: held-out ConvNeXt accuracy for class y (main metric, with a 95% interval and the
        per-sample correctness saved for paired comparisons), FID-2048 against the
        class's CIFAR-10 train + test images (TFG's reference set), LPIPS (AlexNet) mean pairwise
        distance over random pairs, guidance-classifier log p(y | x0) mean with a 95% interval.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import estimators as est
from eval_offline import plug_in, pool_from
from image_models import REPO, Classifier, TFGDiffusion, use_tf32


def sample(args):
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    pools = None
    if args.config in ('lidar', 'concatenated', 'bar_mixture', 'weighted_average'):
        zb, lrb = pool_from(args.base, args.target, args.lam, dev)
        zt, lrt = pool_from(args.tilt, args.target, args.lam, dev)
        pools = est.Pools.build(zb, lrb, zt, lrt)
    gen = torch.Generator(dev).manual_seed(args.seed * 100_003 + args.shard)
    imgs, lps = [], []
    t0 = time.time()
    for b0 in range(0, args.n, args.batch):
        x = diff.prior(min(args.batch, args.n - b0), gen)
        for i in range(diff.n_steps):
            shift = None
            if args.config == 'plug_in':
                shift = torch.cat([plug_in(diff, clf, x[c:c + args.grad_batch].flatten(1), i, args.target, args.lam,
                                           diff.shape) for c in range(0, x.shape[0], args.grad_batch)]).view_as(x)
            elif pools is not None:
                with torch.no_grad():
                    xf = x.flatten(1)
                    if args.config == 'weighted_average':
                        g = est.estimate_all(xf, pools, diff.abar[i])[0]['weighted_average']
                    elif args.config == 'concatenated':
                        g = est.pool_gradient(xf, pools.z, pools.log_r, diff.abar[i])[0]
                    else:
                        g = est.estimate_core(xf, pools, diff.abar[i])['g_mix' if args.config == 'bar_mixture' else 'g_lidar']
                    shift = g.view_as(x)
            with torch.no_grad():
                mu, _, _ = diff.mean(x, i)
                x = diff.step(mu, i, gen, shift)
        with torch.no_grad():
            lps.append(args.lam * clf.logp(x)[:, args.target].cpu())
        imgs.append(((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu())
        print(f'{b0 + x.shape[0]}/{args.n} {time.time() - t0:.0f} s', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out / f'samples_{args.config}_c{args.target}_s{args.seed}_shard{args.shard}.pt'
    torch.save({'images': torch.cat(imgs), 'log_r': torch.cat(lps), 'meta': {'args': vars(args), 'seconds': time.time() - t0}}, name)
    print(json.dumps({'saved': str(name)}))


def real_class_images(data_path, c):
    import torchvision
    xs = []
    for train in (True, False):
        ds = torchvision.datasets.CIFAR10(root=data_path, train=train, download=False)
        xs.append(ds.data[np.asarray(ds.targets) == c])
    return torch.from_numpy(np.concatenate(xs)).permute(0, 3, 1, 2).contiguous()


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
    rows, real_stats = [], {}
    groups = {}
    for p in args.samples:
        d = torch.load(p, map_location='cpu')
        a = d['meta']['args']
        groups.setdefault((a['config'], a['target']), []).append(d)
    for (config, c), ds in sorted(groups.items()):
        imgs = torch.cat([d['images'] for d in ds])
        log_r = torch.cat([d['log_r'] for d in ds]).double()
        if c not in real_stats:
            f = inception_features(real_class_images(args.data_path, c), inception, dev)
            real_stats[c] = (f.mean(0), np.cov(f, rowvar=False))
        f = inception_features(imgs, inception, dev)
        fid = float(calculate_frechet_distance(*real_stats[c], f.mean(0), np.cov(f, rowvar=False)))
        with torch.no_grad():
            correct = torch.cat([held(pixel_values=px.to(dev)).logits.argmax(-1).cpu() == c
                                 for px in processed_batches(imgs, held_proc)]).double()
            acc = float(correct.mean())
            acc_se = float(correct.std() / np.sqrt(len(correct)))
            g = torch.Generator().manual_seed(0)
            i, j = torch.randint(0, len(imgs), (2, args.lpips_pairs), generator=g)
            keep = i != j
            i, j = i[keep], j[keep]
            dist = []
            for b in range(0, len(i), 500):
                xa = imgs[i[b:b + 500]].to(dev).float() / 127.5 - 1
                xb = imgs[j[b:b + 500]].to(dev).float() / 127.5 - 1
                dist.append(lp_net(xa, xb).flatten().cpu())
            dist = torch.cat(dist).double()
        se = float(log_r.std() / np.sqrt(len(log_r)))
        rows.append({'config': config, 'class': c, 'n': len(imgs), 'heldout_acc': acc,
                     'heldout_acc_ci': [acc - 1.96 * acc_se, acc + 1.96 * acc_se],
                     'heldout_correct': correct.int().tolist(), 'fid': fid,
                     'lpips_div': float(dist.mean()), 'log_r_mean': float(log_r.mean()),
                     'log_r_ci': [float(log_r.mean()) - 1.96 * se, float(log_r.mean()) + 1.96 * se]})
        print(json.dumps(rows[-1]), flush=True)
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
    ap.add_argument('--config', choices=['zero', 'lidar', 'concatenated', 'bar_mixture', 'weighted_average', 'plug_in'])
    ap.add_argument('--base', nargs='*', default=[])
    ap.add_argument('--tilt', nargs='*', default=[])
    ap.add_argument('--target', type=int)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--n', type=int)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--grad-batch', type=int, default=256)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--samples', nargs='*', default=[])
    ap.add_argument('--data-path')
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--lpips-pairs', type=int, default=2000)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sample(args) if args.mode == 'sample' else evaluate(args)


if __name__ == '__main__':
    main()
